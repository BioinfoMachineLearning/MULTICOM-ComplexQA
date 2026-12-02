#!/usr/bin/env python3
"""Generate MULTICOM EMA (QA) predictions for a pool of protein complex models.

Input : a FASTA file with the complex sequence(s) and a directory of models.
Output: one CASP QA-format prediction file per MULTICOM group
        (MULTICOM_AI.txt, MULTICOM_Agent.txt, MULTICOM_Ligand.txt).

Steps
  1. GATE (inference_multimer.py)        -> gate_nonaf_summary.csv + feature/
  2. Pairwise MMalign (MULTICOM4)         -> multieva.csv (PSS_mmalign_raw)
  3. Collect the scores                   -> all_predictions_merged.csv
  4. Per-group global + interface scores  -> MULTICOM_*.txt

Steps whose outputs already exist in --output_dir are skipped, so a run can be
resumed, or step 4 re-run alone on an existing output directory.

Example
  python run_ema.py \
      --fasta_path H1234.fasta \
      --model_dir models/H1234 \
      --output_dir output/H1234 \
      --gate_dir /path/to/gate \
      --pairwise_mmalign_script /path/to/MULTICOM4/multicom4/multimer_structure_evaluation/pairwise_mmalign_run.py \
      --mmalign_program /path/to/MMalign
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import pandas as pd

# =========================================================
# Settings
# =========================================================
INTERFACE_CONTACT_CUTOFF = 8.0
MIN_INTER_CHAIN_CONTACTS = 1
INTERFACE_JACCARD_THRESHOLD = 0.75


def get_default_interface_nprocs():
    """Worker processes for interface parsing. Override with INTERFACE_NPROCS=N (1 = serial)."""
    try:
        env_nprocs = int(os.environ.get("INTERFACE_NPROCS", "0"))
    except ValueError:
        env_nprocs = 0
    if env_nprocs > 0:
        return env_nprocs
    return max(1, cpu_count() or 1)


INTERFACE_NPROCS = get_default_interface_nprocs()


# =========================================================
# Step 3: collect scores into all_predictions_merged.csv
# =========================================================
# method name -> (file relative to the output dir, score column)
SINGLE_FILE_METHODS = {
    "PSS_mmalign_raw": ("multieva.csv", "MMalign score"),
    "PSS_usalign": ("gate_nonaf_summary.csv", "pairwise_usalign"),
    "PSS_mmalign": ("gate_nonaf_summary.csv", "pairwise_aligned"),
    "enqa_norm": ("gate_nonaf_summary.csv", "enqa_norm"),
}

# method name -> glob of GATE ensemble predictions (averaged over the ensemble runs)
GATE_ENSEMBLE_METHODS = {
    "gate-noaf-v7_gcpnet": "*/prediction/casp15_official_v7_gcpnet/ensemble.csv",
}


def _guess_model_column(df):
    lower_map = {c.lower(): c for c in df.columns}
    for c in ["model", "model_name", "modelname", "filename", "name", "pdb", "decoy"]:
        if c in lower_map:
            return lower_map[c]
    return df.columns[0]


def _model_score_df(df, score_col, method_name):
    out = df[[_guess_model_column(df), score_col]].copy()
    out.columns = ["model", method_name]
    out["model"] = out["model"].astype(str).str.strip().str.replace(r"\.pdb$", "", regex=True)
    return out.drop_duplicates(subset=["model"])


def collect_predictions(output_dir):
    method_dfs = []

    for method_name, pattern in GATE_ENSEMBLE_METHODS.items():
        files = sorted(glob.glob(os.path.join(output_dir, pattern)))
        dfs = []
        for i, f in enumerate(files, start=1):
            df = pd.read_csv(f)
            if "score" in df.columns:
                dfs.append(_model_score_df(df, "score", "score_%d" % i))
        if not dfs:
            raise FileNotFoundError("No GATE ensemble predictions found: %s" % os.path.join(output_dir, pattern))
        merged = dfs[0]
        for df in dfs[1:]:
            merged = pd.merge(merged, df, on="model", how="outer")
        merged[method_name] = merged[[c for c in merged.columns if c != "model"]].mean(axis=1, skipna=True)
        method_dfs.append(merged[["model", method_name]])

    for method_name, (rel_path, score_col) in SINGLE_FILE_METHODS.items():
        path = os.path.join(output_dir, rel_path)
        df = pd.read_csv(path)
        if score_col not in df.columns:
            raise KeyError("%s is missing column '%s'" % (path, score_col))
        method_dfs.append(_model_score_df(df, score_col, method_name))

    merged_df = method_dfs[0]
    for df in method_dfs[1:]:
        merged_df = pd.merge(merged_df, df, on="model", how="outer")
    merged_df = merged_df.sort_values("model").reset_index(drop=True)

    out_csv = os.path.join(output_dir, "all_predictions_merged.csv")
    merged_df.to_csv(out_csv, index=False)
    print("[INFO] Wrote %s" % out_csv)
    return out_csv


# =========================================================
# Step 4: per-group global + interface scores -> CASP QA files
# =========================================================
def parse_score_fields(score_fields):
    return [x.strip() for x in score_fields.split(",") if x.strip()]


def compute_average_score(df, score_fields, score_label):
    fields = parse_score_fields(score_fields)
    if not fields:
        raise ValueError("No score fields provided for %s" % score_label)

    missing = [f for f in fields if f not in df.columns]
    if missing:
        raise KeyError(
            "Missing columns for %s: %s\nAvailable columns: %s"
            % (score_label, missing, list(df.columns))
        )

    return df[fields].mean(axis=1)


def _looks_like_extensionless_pdb(path, max_lines=200):
    """Return True when an extensionless file appears to contain PDB records."""
    try:
        with open(path, "r", errors="ignore") as f:
            for line_index, line in enumerate(f):
                if line.startswith(("ATOM", "HETATM", "MODEL")):
                    return True
                if line_index + 1 >= max_lines:
                    break
    except Exception:
        return False
    return False


def build_model_file_index(modeldir):
    """Index processed interface models, including extensionless PDB files.

    The chain-normalization script writes processed PDB-format models without a
    .pdb extension. Chain-map JSON files are stored in a separate sibling
    directory named processed_modeldir + "_chain_mapping_json".
    """
    file_index = {}

    if not modeldir or not os.path.isdir(modeldir):
        return file_index

    for root, _, files in os.walk(modeldir):
        for fn in files:
            full = os.path.join(root, fn)
            if not os.path.isfile(full):
                continue

            suffix = Path(fn).suffix.lower()
            if suffix in (".pdb", ".ent"):
                pass
            elif suffix == "" and _looks_like_extensionless_pdb(full):
                pass
            else:
                continue

            base = os.path.basename(fn)
            stem = os.path.splitext(base)[0]
            normalized = normalize_model_name(base)

            for key in (base, stem, normalized):
                if key and key not in file_index:
                    file_index[key] = full

    return file_index


def resolve_model_file(model_name, modeldir, file_index):
    base = os.path.basename(str(model_name))
    stem = os.path.splitext(base)[0]
    normalized = normalize_model_name(model_name)

    candidates = [str(model_name), base, stem, normalized]
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand in file_index:
            return file_index[cand]

    for cand in (str(model_name), base, stem, normalized):
        direct = os.path.join(modeldir, cand)
        if os.path.isfile(direct):
            return direct

    return None


def read_chain_entity_map_from_fasta(fastafile):
    chain_to_seq = {}
    current_header = None
    seq_chunks = []

    with open(fastafile, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    chain_id = current_header.split("_")[-1] if "_" in current_header else current_header
                    chain_to_seq[chain_id] = "".join(seq_chunks)
                current_header = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line)

        if current_header is not None:
            chain_id = current_header.split("_")[-1] if "_" in current_header else current_header
            chain_to_seq[chain_id] = "".join(seq_chunks)

    seq_to_entity = {}
    chain_to_entity = {}
    entity_count = 0

    for chain_id in sorted(chain_to_seq.keys()):
        seq = chain_to_seq[chain_id]
        if seq not in seq_to_entity:
            entity_count += 1
            seq_to_entity[seq] = "E%d" % entity_count
        chain_to_entity[chain_id] = seq_to_entity[seq]

    return chain_to_seq, chain_to_entity


def parse_pdb_atoms_by_chain_residue(pdb_file):
    atoms = {}

    with open(pdb_file, "r") as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if len(line) < 54:
                continue

            atom_name = line[12:16].strip()
            altloc = line[16].strip()
            chain_id = line[21].strip() or "_"
            resseq = line[22:26].strip()

            if altloc not in ("", "A"):
                continue

            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if element == "H" or atom_name.startswith("H"):
                continue

            try:
                resseq_int = int(resseq)
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            if chain_id not in atoms:
                atoms[chain_id] = {}
            if resseq_int not in atoms[chain_id]:
                atoms[chain_id][resseq_int] = []
            atoms[chain_id][resseq_int].append((x, y, z))

    return atoms


def extract_interfaces_from_pdb(pdb_file, cutoff=INTERFACE_CONTACT_CUTOFF, min_contacts=MIN_INTER_CHAIN_CONTACTS):
    print("[INFO] Parsing PDB file for interfaces: %s" % pdb_file)
    atoms = parse_pdb_atoms_by_chain_residue(pdb_file)
    print("[INFO] Found %d chains in %s" % (len(atoms), pdb_file))

    chains = sorted(atoms.keys())
    cutoff2 = cutoff * cutoff
    interfaces = []

    for i in range(len(chains)):
        for j in range(i + 1, len(chains)):
            c1 = chains[i]
            c2 = chains[j]
            residues1 = set()
            residues2 = set()
            ncontacts = 0

            for r1, coords1 in atoms[c1].items():
                for r2, coords2 in atoms[c2].items():
                    contacted = False
                    for x1, y1, z1 in coords1:
                        for x2, y2, z2 in coords2:
                            dx = x1 - x2
                            dy = y1 - y2
                            dz = z1 - z2
                            if dx * dx + dy * dy + dz * dz <= cutoff2:
                                residues1.add(r1)
                                residues2.add(r2)
                                ncontacts += 1
                                contacted = True
                                break
                        if contacted:
                            break

            if ncontacts >= min_contacts:
                interfaces.append({
                    "pair": "%s%s" % (c1, c2),
                    "chain1": c1,
                    "chain2": c2,
                    "residues1": residues1,
                    "residues2": residues2,
                    "ncontacts": ncontacts,
                })

    return interfaces


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


def same_interface_type(iface1, iface2, chain_to_entity):
    e11 = chain_to_entity.get(iface1["chain1"], iface1["chain1"])
    e12 = chain_to_entity.get(iface1["chain2"], iface1["chain2"])
    e21 = chain_to_entity.get(iface2["chain1"], iface2["chain1"])
    e22 = chain_to_entity.get(iface2["chain2"], iface2["chain2"])

    if e11 == e21 and e12 == e22:
        s1 = jaccard(iface1["residues1"], iface2["residues1"])
        s2 = jaccard(iface1["residues2"], iface2["residues2"])
        if s1 >= INTERFACE_JACCARD_THRESHOLD and s2 >= INTERFACE_JACCARD_THRESHOLD:
            return True

    if e11 == e22 and e12 == e21:
        s1 = jaccard(iface1["residues1"], iface2["residues2"])
        s2 = jaccard(iface1["residues2"], iface2["residues1"])
        if s1 >= INTERFACE_JACCARD_THRESHOLD and s2 >= INTERFACE_JACCARD_THRESHOLD:
            return True

    return False


def normalize_model_name(model_name):
    """Normalize model names so JSON names and CSV/PDB names can be matched."""
    base = os.path.basename(str(model_name))
    stem = os.path.splitext(base)[0]
    return stem


def canonical_chain_pair(chain1, chain2):
    """Return a stable chain-pair token such as AB.

    The CASP output usually reports pairs as AB, AC, etc. The PDB interface
    extraction already uses sorted chains, but pairwise JSON files may still be
    read in either target/model direction. Sorting here makes AB and BA share
    one score bucket.
    """
    c1 = str(chain1).strip()
    c2 = str(chain2).strip()
    if c1 <= c2:
        return "%s%s" % (c1, c2)
    return "%s%s" % (c2, c1)


def _contains_chain_map_files(root):
    if not root or not os.path.isdir(root):
        return False

    for _, _, files in os.walk(root):
        if any(fn.endswith(".chain_map.json") for fn in files):
            return True
    return False


def _contains_processed_model_files(root):
    """Return True when root contains at least one processed PDB model."""
    return bool(build_model_file_index(root))


def resolve_processed_interface_model_dir(
    outputdir,
    pairwise_interface_score_dir=None,
    processed_interface_modeldir=None,
):
    """Find the directory containing processed interface model files.

    Chain-map JSON files are no longer required to be inside this directory.
    """
    if processed_interface_modeldir:
        explicit_dir = os.path.abspath(processed_interface_modeldir)
        if not os.path.isdir(explicit_dir):
            raise FileNotFoundError(
                "Processed interface model directory not found: %s"
                % explicit_dir
            )
        if not _contains_processed_model_files(explicit_dir):
            raise FileNotFoundError(
                "No processed PDB model files found under %s"
                % explicit_dir
            )
        return explicit_dir

    candidates = []

    if pairwise_interface_score_dir:
        score_parent = os.path.dirname(pairwise_interface_score_dir)
        candidates.extend(
            [
                score_parent,
                os.path.join(score_parent, "models"),
                os.path.join(score_parent, "processed_models"),
                os.path.dirname(score_parent),
            ]
        )

    if outputdir:
        candidates.extend(
            [
                os.path.join(outputdir, "feature", "interface_pairwise", "models"),
                os.path.join(outputdir, "feature", "interface_pairwise", "processed_models"),
                os.path.join(outputdir, "feature", "interface_pairwise"),
                os.path.join(outputdir, "feature"),
                outputdir,
            ]
        )

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        candidate = os.path.abspath(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if _contains_processed_model_files(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not find processed interface model files. Pass "
        "processed_interface_modeldir explicitly. Searched: %s"
        % unique_candidates
    )


def resolve_processed_chain_mapping_dir(
    processed_interface_modeldir,
    processed_chain_mapping_dir=None,
):
    """Find the separate directory containing *.chain_map.json files."""
    candidates = []

    if processed_chain_mapping_dir:
        candidates.append(processed_chain_mapping_dir)

    if processed_interface_modeldir:
        normalized_modeldir = os.path.normpath(processed_interface_modeldir)
        candidates.append(normalized_modeldir + "_chain_mapping_json")

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        candidate = os.path.abspath(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if _contains_chain_map_files(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not find *.chain_map.json files. Expected the preprocessing "
        "output directory plus '_chain_mapping_json', or pass "
        "processed_chain_mapping_dir explicitly. Searched: %s"
        % unique_candidates
    )


def load_processed_chain_maps(processed_chain_mapping_dir):
    """Load exact processed-chain -> original-chain maps for every model."""
    chain_maps = {}

    for root, _, files in os.walk(processed_chain_mapping_dir):
        for filename in files:
            if not filename.endswith(".chain_map.json"):
                continue

            mapping_file = os.path.join(root, filename)
            try:
                with open(mapping_file, "r") as f:
                    data = json.load(f)
            except Exception as e:
                raise RuntimeError(
                    "Could not read chain-map file %s: %s" % (mapping_file, e)
                )

            processed_to_original = data.get("processed_to_original", {})
            if not isinstance(processed_to_original, dict) or not processed_to_original:
                raise ValueError(
                    "Missing processed_to_original mapping in %s" % mapping_file
                )

            normalized_map = {}
            original_ids = set()
            for processed_chain, original_chain in processed_to_original.items():
                processed_chain = str(processed_chain).strip()
                original_chain = str(original_chain).strip()

                if not processed_chain or not original_chain:
                    raise ValueError(
                        "Empty chain ID in mapping file %s" % mapping_file
                    )
                if processed_chain in normalized_map:
                    raise ValueError(
                        "Duplicate processed chain %s in %s"
                        % (processed_chain, mapping_file)
                    )
                if original_chain in original_ids:
                    raise ValueError(
                        "Duplicate original chain %s in %s"
                        % (original_chain, mapping_file)
                    )

                normalized_map[processed_chain] = original_chain
                original_ids.add(original_chain)

            model_keys = []
            source_model = data.get("source_model", "")
            processed_model = data.get("processed_model", "")
            sidecar_model = filename[: -len(".chain_map.json")]

            for model_value in (source_model, processed_model, sidecar_model):
                if model_value:
                    model_keys.append(normalize_model_name(model_value))

            for model_key in model_keys:
                existing = chain_maps.get(model_key)
                if existing is not None and existing != normalized_map:
                    raise ValueError(
                        "Conflicting chain maps found for model %s" % model_key
                    )
                chain_maps[model_key] = normalized_map

    if not chain_maps:
        raise FileNotFoundError(
            "No *.chain_map.json files found under %s"
            % processed_chain_mapping_dir
        )

    return chain_maps


def get_processed_to_original_chain_map(model_name, processed_chain_maps):
    norm_model = normalize_model_name(model_name)
    chain_map = processed_chain_maps.get(norm_model)
    if chain_map is None:
        raise KeyError(
            "No processed-to-original chain map found for model %s"
            % model_name
        )
    return chain_map


def translate_processed_pair_to_original(
    model_name,
    processed_pair,
    processed_chain_maps,
):
    """Translate one processed JSON/PDB pair to the original model chain IDs."""
    chain_map = get_processed_to_original_chain_map(
        model_name,
        processed_chain_maps,
    )

    if isinstance(processed_pair, (list, tuple)) and len(processed_pair) >= 2:
        processed_chain1 = str(processed_pair[0]).strip()
        processed_chain2 = str(processed_pair[1]).strip()
    else:
        pair_text = str(processed_pair).strip()
        if len(pair_text) != 2:
            raise ValueError(
                "Expected a two-character processed chain pair, got '%s' for %s"
                % (pair_text, model_name)
            )
        processed_chain1 = pair_text[0]
        processed_chain2 = pair_text[1]

    missing = [
        chain_id
        for chain_id in (processed_chain1, processed_chain2)
        if chain_id not in chain_map
    ]
    if missing:
        raise KeyError(
            "Processed chain(s) %s are absent from the chain map for %s"
            % (missing, model_name)
        )

    return canonical_chain_pair(
        chain_map[processed_chain1],
        chain_map[processed_chain2],
    )


def validate_processed_interface_models(
    model_names,
    processed_interface_modeldir,
    file_index,
    processed_chain_maps,
):
    missing_models = []
    missing_maps = []

    for model_name in model_names:
        norm_model = normalize_model_name(model_name)

        if resolve_model_file(
            model_name,
            processed_interface_modeldir,
            file_index,
        ) is None:
            missing_models.append(str(model_name))

        if norm_model not in processed_chain_maps:
            missing_maps.append(str(model_name))

    if missing_models or missing_maps:
        messages = []
        if missing_models:
            messages.append(
                "processed model files missing for %d models (examples: %s)"
                % (len(missing_models), missing_models[:20])
            )
        if missing_maps:
            messages.append(
                "chain maps missing for %d models (examples: %s)"
                % (len(missing_maps), missing_maps[:20])
            )

        raise FileNotFoundError(
            "; ".join(messages)
            + ". Processed interface root: %s"
            % processed_interface_modeldir
        )


def safe_float(value):
    try:
        value = float(value)
    except Exception:
        return None
    if math.isnan(value):
        return None
    return value


def format_score(value, digits=5):
    """Format numeric scores without scientific notation.

    Example:
        6e-05 -> 0.00006
        0.001 -> 0.001
        0.0 -> 0.0
    """
    try:
        value = float(value)
    except Exception:
        value = 0.0

    if math.isnan(value):
        value = 0.0

    text = f"{value:.{digits}f}"
    text = text.rstrip("0").rstrip(".")

    if text == "" or text == "-0":
        text = "0"
    if "." not in text:
        text += ".0"

    return text


def add_interface_values_from_json(data, score_cache, method_name, interface_key, score_key):
    """Add per-interface values from one pairwise JSON record to score_cache.

    JSON interface rows have the format:
        [trg_chain1, trg_chain2, mdl_chain1, mdl_chain2]

    Therefore, when scoring trg_file we use the first two chains; when scoring
    mdl_file we use the last two chains. The score itself is the same pairwise
    interface similarity value for that aligned interface.
    """
    trg_model = normalize_model_name(data.get("trg_file", ""))
    mdl_model = normalize_model_name(data.get("mdl_file", ""))
    interfaces = data.get(interface_key, []) or []
    scores = data.get(score_key, []) or []

    if not trg_model or not mdl_model:
        return

    for iface, score in zip(interfaces, scores):
        if not isinstance(iface, (list, tuple)) or len(iface) < 4:
            continue

        score_value = safe_float(score)
        if score_value is None:
            continue

        trg_pair = canonical_chain_pair(iface[0], iface[1])
        mdl_pair = canonical_chain_pair(iface[2], iface[3])

        score_cache.setdefault(trg_model, {}).setdefault(method_name, {}).setdefault(trg_pair, []).append(score_value)
        score_cache.setdefault(mdl_model, {}).setdefault(method_name, {}).setdefault(mdl_pair, []).append(score_value)


def merge_raw_interface_score_cache(dst, src):
    """Merge one worker's raw model/method/pair score lists into dst."""
    for model_name, method_dict in src.items():
        dst_model = dst.setdefault(model_name, {})
        for method_name, pair_dict in method_dict.items():
            dst_method = dst_model.setdefault(method_name, {})
            for pair, values in pair_dict.items():
                dst_method.setdefault(pair, []).extend(values)


def load_one_pairwise_interface_json(json_file):
    """Worker: load one pairwise JSON and return raw per-interface scores."""
    local_cache = {}

    try:
        with open(json_file, "r") as f:
            data = json.load(f)
    except Exception as e:
        return local_cache, "[WARN] Could not read pairwise score JSON %s: %s" % (json_file, e)

    add_interface_values_from_json(
        data=data,
        score_cache=local_cache,
        method_name="dockq",
        interface_key="dockq_interfaces",
        score_key="dockq_scores",
    )
    add_interface_values_from_json(
        data=data,
        score_cache=local_cache,
        method_name="qsscore_qsbest",
        interface_key="qs_interfaces",
        score_key="per_interface_qs_best",
    )
    add_interface_values_from_json(
        data=data,
        score_cache=local_cache,
        method_name="qsscore_global",
        interface_key="qs_interfaces",
        score_key="per_interface_qs_global",
    )

    return local_cache, None


def load_pairwise_interface_score_cache(pairwise_score_dir):
    """Load pairwise DockQ/QS JSON files and average scores per model/interface.

    Returns:
        {
          model_name: {
            "dockq": {"AB": avg_score, ...},
            "qsscore_qsbest": {"AB": avg_score, ...},
            "qsscore_global": {"AB": avg_score, ...},
          },
          ...
        }
    """
    averaged_cache = {}

    if not pairwise_score_dir or not os.path.isdir(pairwise_score_dir):
        print("[WARN] Pairwise interface score directory not found: %s" % pairwise_score_dir)
        return averaged_cache

    raw_cache = {}
    json_files = sorted([
        os.path.join(pairwise_score_dir, fn)
        for fn in os.listdir(pairwise_score_dir)
        if fn.endswith(".json")
    ])

    print("[INFO] Loading %d pairwise interface score JSON files from %s" % (len(json_files), pairwise_score_dir))

    if not json_files:
        return averaged_cache

    nprocs = max(1, min(INTERFACE_NPROCS, len(json_files)))

    if nprocs > 1:
        chunksize = max(1, len(json_files) // (nprocs * 4))
        print("[INFO] Loading pairwise interface JSON files with %d processes" % nprocs)
        with Pool(processes=nprocs) as pool:
            for local_cache, warning in pool.imap_unordered(load_one_pairwise_interface_json, json_files, chunksize=chunksize):
                if warning:
                    print(warning)
                merge_raw_interface_score_cache(raw_cache, local_cache)
    else:
        for json_file in json_files:
            local_cache, warning = load_one_pairwise_interface_json(json_file)
            if warning:
                print(warning)
            merge_raw_interface_score_cache(raw_cache, local_cache)

    for model_name, method_dict in raw_cache.items():
        averaged_cache[model_name] = {}
        for method_name, pair_dict in method_dict.items():
            averaged_cache[model_name][method_name] = {}
            for pair, values in pair_dict.items():
                if values:
                    averaged_cache[model_name][method_name][pair] = float(sum(values) / len(values))

    print("[INFO] Loaded pairwise interface scores for %d models" % len(averaged_cache))
    return averaged_cache


def resolve_pairwise_interface_score_dir(outputdir, pairwise_interface_score_dir=None):
    """Find the pairwise interface JSON score directory.

    Common layouts include:
        model_outdir/feature/interface_pairwise/scores
        target_workdir/feature/interface_pairwise/scores
    """
    candidates = []

    if pairwise_interface_score_dir:
        candidates.append(pairwise_interface_score_dir)

    if outputdir:
        candidates.append(os.path.join(outputdir, "feature", "interface_pairwise", "scores"))
        candidates.append(os.path.join(os.path.dirname(outputdir), "feature", "interface_pairwise", "scores"))

    unique_candidates = []
    seen = set()
    for path in candidates:
        if path and path not in seen:
            seen.add(path)
            unique_candidates.append(path)

    for path in unique_candidates:
        if os.path.isdir(path):
            return path

    if unique_candidates:
        return unique_candidates[-1]

    return None


def normalize_interface_method_name(method):
    """Map method names to keys stored in the pairwise JSON cache."""
    method_key = str(method).strip().lower()

    # The cache stores QS-best and QS-global separately.
    # Treat the generic names as QS-best because this is the common CASP interface metric.
    if method_key in (
        "qs",
        "qs_best",
        "qsscore",
        "qs_score",
        "per_interface_qs_best",
        "qsscore_qsbest",
    ):
        return "qsscore_qsbest"

    if method_key in (
        "qs_global",
        "qsscore_global",
        "per_interface_qs_global",
    ):
        return "qsscore_global"

    if method_key in ("dockq", "dockq_score", "dockq_scores"):
        return "dockq"

    return method_key


def get_pairwise_interface_score(model_name, pair, interface_methods, pairwise_interface_scores):
    """Return averaged pairwise JSON score for one model and one chain pair."""
    norm_model = normalize_model_name(model_name)

    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
        pair_key = canonical_chain_pair(pair[0], pair[1])
    else:
        pair_key = str(pair).strip()
        if len(pair_key) == 2:
            pair_key = canonical_chain_pair(pair_key[0], pair_key[1])

    values = []
    model_scores = pairwise_interface_scores.get(norm_model, {})

    for method in interface_methods:
        method_key = normalize_interface_method_name(method)
        value = model_scores.get(method_key, {}).get(pair_key)
        if value is not None:
            values.append(float(value))

    if values:
        return float(sum(values) / len(values))

    return None


def collapse_to_distinct_interface_groups(interfaces, chain_to_entity):
    """Group equivalent physical interfaces.

    Chains with the same sequence are mapped to the same entity by
    read_chain_entity_map_from_fasta(). Interfaces are then merged only when
    they have compatible entity types and similar contacted residue sets.

    Returns a list of groups. Each group contains the raw chain-pair interfaces
    that should be merged into one reported interface score.
    """
    groups = []

    for iface in interfaces:
        placed = False
        for group in groups:
            if same_interface_type(iface, group[0], chain_to_entity):
                group.append(iface)
                placed = True
                break
        if not placed:
            groups.append([iface])

    groups = sorted(
        groups,
        key=lambda group: sorted(group, key=lambda x: (-x["ncontacts"], x["pair"]))[0]["pair"]
    )
    return groups


def extract_interface_groups_for_one_model(task):
    """Worker: parse one model PDB and return collapsed interface groups.

    Returning an empty list preserves the existing fallback path, where JSON
    interface pairs are used directly if PDB-based grouping is unavailable.
    """
    model_name, model_file, chain_to_entity = task
    norm_model = normalize_model_name(model_name)

    if model_file is None:
        return norm_model, [], "[WARN] Could not find model file for %s; using JSON pairs without PDB grouping" % model_name

    try:
        raw_interfaces = extract_interfaces_from_pdb(model_file)
        interface_groups = collapse_to_distinct_interface_groups(raw_interfaces, chain_to_entity)
        return norm_model, interface_groups, None
    except Exception as e:
        return norm_model, [], "[WARN] Could not extract PDB interfaces for %s (%s): %s" % (model_name, model_file, e)


def precompute_interface_group_cache(model_names, modeldir, file_index, chain_to_entity, nprocs=None):
    """Precompute PDB-based interface groups for all models, optionally in parallel."""
    if nprocs is None:
        nprocs = INTERFACE_NPROCS

    tasks = []
    seen = set()
    interface_group_cache = {}

    for model_name in model_names:
        norm_model = normalize_model_name(model_name)
        if norm_model in seen:
            continue
        seen.add(norm_model)
        model_file = resolve_model_file(model_name, modeldir, file_index)
        tasks.append((model_name, model_file, chain_to_entity))

    if not tasks:
        return interface_group_cache

    nprocs = max(1, min(int(nprocs), len(tasks)))
    print("[INFO] Precomputing interface groups for %d models with %d processes" % (len(tasks), nprocs))

    if nprocs > 1:
        chunksize = max(1, len(tasks) // (nprocs * 4))
        with Pool(processes=nprocs) as pool:
            for norm_model, interface_groups, warning in pool.imap_unordered(
                extract_interface_groups_for_one_model,
                tasks,
                chunksize=chunksize,
            ):
                if warning:
                    print(warning)
                interface_group_cache[norm_model] = interface_groups
    else:
        for task in tasks:
            norm_model, interface_groups, warning = extract_interface_groups_for_one_model(task)
            if warning:
                print(warning)
            interface_group_cache[norm_model] = interface_groups

    return interface_group_cache


def get_interface_groups_for_model(model_name, modeldir, fastafile, file_index, interface_group_cache, chain_to_entity):
    """Use the model PDB to find and merge equivalent interfaces for one model."""
    norm_model = normalize_model_name(model_name)

    if norm_model in interface_group_cache:
        return interface_group_cache[norm_model]

    model_file = resolve_model_file(model_name, modeldir, file_index)
    if model_file is None:
        print("[WARN] Could not find model file for %s; using JSON pairs without PDB grouping" % model_name)
        interface_group_cache[norm_model] = []
        return []

    raw_interfaces = extract_interfaces_from_pdb(model_file)
    interface_groups = collapse_to_distinct_interface_groups(raw_interfaces, chain_to_entity)
    interface_group_cache[norm_model] = interface_groups
    return interface_groups


def score_interface_group(model_name, interface_group, interface_methods, pairwise_interface_scores):
    """Average JSON scores over all chain pairs merged into one interface group."""
    values = []

    for iface in interface_group:
        pair = iface["pair"]
        score = get_pairwise_interface_score(
            model_name=model_name,
            pair=pair,
            interface_methods=interface_methods,
            pairwise_interface_scores=pairwise_interface_scores,
        )
        if score is not None:
            values.append(float(score))

    if values:
        return float(sum(values) / len(values))

    return 0.0


def representative_pair_for_group(
    model_name,
    interface_group,
    processed_chain_maps,
):
    """Choose a processed representative and report its original chain pair."""
    if not interface_group:
        return "NA"

    representative = sorted(
        interface_group,
        key=lambda x: (-x["ncontacts"], x["pair"]),
    )[0]

    return translate_processed_pair_to_original(
        model_name=model_name,
        processed_pair=representative["pair"],
        processed_chain_maps=processed_chain_maps,
    )


def get_json_pairs_for_model(model_name, interface_methods, pairwise_interface_scores):
    """Fallback: return JSON pairs if PDB-based interface extraction fails."""
    norm_model = normalize_model_name(model_name)
    model_scores = pairwise_interface_scores.get(norm_model, {})

    pairs = set()
    for method in interface_methods:
        method_key = normalize_interface_method_name(method)
        pairs.update(model_scores.get(method_key, {}).keys())

    return sorted(pairs)


def build_interface_text_for_model(
    model_name,
    modeldir,
    fastafile,
    interface_methods,
    file_index,
    interface_group_cache,
    pairwise_interface_scores,
    chain_to_entity,
    processed_chain_maps,
):
    """Build CASP interface text with original model chain IDs.

    Processed PDB chain IDs are used internally because the pairwise JSON scores
    and the reindexed PDB geometry use that chain space. Every reported pair is
    translated through the exact per-model processed->original chain map.
    """
    interface_groups = get_interface_groups_for_model(
        model_name=model_name,
        modeldir=modeldir,
        fastafile=fastafile,
        file_index=file_index,
        interface_group_cache=interface_group_cache,
        chain_to_entity=chain_to_entity,
    )

    labeled_scores = []

    if interface_groups:
        for group in interface_groups:
            original_pair = representative_pair_for_group(
                model_name=model_name,
                interface_group=group,
                processed_chain_maps=processed_chain_maps,
            )
            score = score_interface_group(
                model_name=model_name,
                interface_group=group,
                interface_methods=interface_methods,
                pairwise_interface_scores=pairwise_interface_scores,
            )
            labeled_scores.append((original_pair, score))
    else:
        # Fallback uses processed JSON pairs for score lookup, but still requires
        # an exact map before writing the original pair label.
        for processed_pair in get_json_pairs_for_model(
            model_name,
            interface_methods,
            pairwise_interface_scores,
        ):
            score = get_pairwise_interface_score(
                model_name=model_name,
                pair=processed_pair,
                interface_methods=interface_methods,
                pairwise_interface_scores=pairwise_interface_scores,
            )
            if score is None:
                score = 0.0

            original_pair = translate_processed_pair_to_original(
                model_name=model_name,
                processed_pair=processed_pair,
                processed_chain_maps=processed_chain_maps,
            )
            labeled_scores.append((original_pair, score))

    if not labeled_scores:
        return "NA:0.0"

    labeled_scores.sort(key=lambda item: item[0])
    return ", ".join(
        "%s:%s" % (pair, format_score(score))
        for pair, score in labeled_scores
    )


def compute_model_interface_score_from_grouped_json(model_name, modeldir, fastafile, interface_methods,
                                                    file_index, interface_group_cache,
                                                    pairwise_interface_scores, chain_to_entity):
    """Compute model-level interface score for ranking from grouped JSON scores.

    This score is not read from all_predictions_merged.csv. It averages the
    merged PDB/sequence-level interface scores whose numeric values are from JSON.
    """
    interface_groups = get_interface_groups_for_model(
        model_name=model_name,
        modeldir=modeldir,
        fastafile=fastafile,
        file_index=file_index,
        interface_group_cache=interface_group_cache,
        chain_to_entity=chain_to_entity,
    )

    values = []
    if interface_groups:
        for group in interface_groups:
            values.append(score_interface_group(
                model_name=model_name,
                interface_group=group,
                interface_methods=interface_methods,
                pairwise_interface_scores=pairwise_interface_scores,
            ))
    else:
        # Fallback: no PDB grouping available, so average available JSON pair scores.
        for pair in get_json_pairs_for_model(model_name, interface_methods, pairwise_interface_scores):
            score = get_pairwise_interface_score(
                model_name=model_name,
                pair=pair,
                interface_methods=interface_methods,
                pairwise_interface_scores=pairwise_interface_scores,
            )
            if score is not None:
                values.append(float(score))

    if values:
        return float(sum(values) / len(values))

    return 0.0


def write_casp_qa_file(outputdir, target_name, server_name, method_text, ranked_df):
    contents = [
        "PFRMAT QA",
        "TARGET %s" % target_name,
        "AUTHOR %s" % server_name,
        "METHOD %s" % method_text,
        "MODEL 1",
        #"QMODE 1",
    ]

    for _, row in ranked_df.iterrows():
        modelname = str(row["model"])
        global_score = format_score(row["global_score"])
        interface_text = str(row["interface_text"])
        contents.append("%s %s %s" % (modelname, global_score, interface_text))

    contents.append("END")

    casp_format_result_file = os.path.join(outputdir, "%s.txt" % server_name)
    with open(casp_format_result_file, "w") as fw:
        fw.write("\n".join(contents) + "\n")

    return casp_format_result_file


def generate_server_prediction_files(
    target_name,
    outputdir,
    modeldir,
    fastafile,
    all_predictions_csv,
    pairwise_interface_score_dir=None,
    processed_interface_modeldir=None,
    processed_chain_mapping_dir=None,
):
    if not os.path.exists(all_predictions_csv):
        raise FileNotFoundError(
            "Expected all_predictions.csv not found: %s"
            % all_predictions_csv
        )

    df = pd.read_csv(all_predictions_csv)
    if "model" not in df.columns:
        raise KeyError("'model' column not found in %s" % all_predictions_csv)

    server_dict = {
        "MULTICOM_Agent": {
            "global_scores": "PSS_mmalign_raw,PSS_usalign",
            # "global_scores": "PSS_mmalign,PSS_usalign",
            "interface_scores": "dockq",
            "method": (
                "Average global scores from PSS_mmalign_raw and PSS_usalign. "
                "Interface accuracy is calculated from pairwise JSON DockQ scores. "
                "Equivalent interfaces are merged in processed, sequence-aligned "
                "models and reported using the original model chain IDs."
            ),
        },
        "MULTICOM_AI": {
            "global_scores": (
                "gate-noaf-v7_gcpnet,PSS_mmalign_raw,"
                "PSS_usalign,PSS_mmalign"
            ),
            #"global_scores": "gate-noaf-v7_gcpnet,PSS_mmalign,PSS_usalign,PSS_mmalign",
            "interface_scores": "qsscore_qsbest",
            "method": (
                "Average global scores from gate-noaf-v7_gcpnet, PSS_mmalign_raw, "
                "PSS_usalign, and PSS_mmalign. Interface accuracy is calculated "
                "from pairwise JSON QS-best scores. Equivalent interfaces are "
                "merged in processed, sequence-aligned models and reported using "
                "the original model chain IDs."
            ),
        },
        "MULTICOM_Ligand": {
            "global_scores": "enqa_norm",
            "interface_scores": "qsscore_global",
            "method": (
                "Average global scores from enqa_norm. Interface accuracy is "
                "calculated from pairwise JSON QS-global scores. Equivalent "
                "interfaces are merged in processed, sequence-aligned models and "
                "reported using the original model chain IDs."
            ),
        },
    }

    resolved_pairwise_dir = resolve_pairwise_interface_score_dir(
        outputdir=outputdir,
        pairwise_interface_score_dir=pairwise_interface_score_dir,
    )
    pairwise_interface_scores = load_pairwise_interface_score_cache(
        resolved_pairwise_dir
    )

    resolved_processed_modeldir = resolve_processed_interface_model_dir(
        outputdir=outputdir,
        pairwise_interface_score_dir=resolved_pairwise_dir,
        processed_interface_modeldir=processed_interface_modeldir,
    )
    resolved_chain_mapping_dir = resolve_processed_chain_mapping_dir(
        processed_interface_modeldir=resolved_processed_modeldir,
        processed_chain_mapping_dir=processed_chain_mapping_dir,
    )
    print(
        "[INFO] Using processed interface models from: %s"
        % resolved_processed_modeldir
    )
    print(
        "[INFO] Using processed-to-original chain maps from: %s"
        % resolved_chain_mapping_dir
    )

    file_index = build_model_file_index(resolved_processed_modeldir)
    processed_chain_maps = load_processed_chain_maps(
        resolved_chain_mapping_dir
    )
    validate_processed_interface_models(
        model_names=df["model"].tolist(),
        processed_interface_modeldir=resolved_processed_modeldir,
        file_index=file_index,
        processed_chain_maps=processed_chain_maps,
    )

    # FASTA chain IDs correspond to processed A/B/C/... chain labels. They are
    # used only for entity-equivalence grouping; final pair labels are restored
    # to the original model IDs through processed_chain_maps.
    _, chain_to_entity = read_chain_entity_map_from_fasta(fastafile)

    interface_group_cache = precompute_interface_group_cache(
        model_names=df["model"].tolist(),
        modeldir=resolved_processed_modeldir,
        file_index=file_index,
        chain_to_entity=chain_to_entity,
    )

    output_files = {}

    for server_name, cfg in server_dict.items():
        tmp_df = df.copy()

        tmp_df["global_score"] = compute_average_score(
            tmp_df,
            cfg["global_scores"],
            "%s global_scores" % server_name,
        )
        interface_methods = parse_score_fields(cfg["interface_scores"])

        # Ranking uses processed chain pairs because that is the chain space of
        # the pairwise JSON files. Translation affects labels, not score values.
        tmp_df["interface_score"] = tmp_df["model"].apply(
            lambda model_name: compute_model_interface_score_from_grouped_json(
                model_name=model_name,
                modeldir=resolved_processed_modeldir,
                fastafile=fastafile,
                interface_methods=interface_methods,
                file_index=file_index,
                interface_group_cache=interface_group_cache,
                pairwise_interface_scores=pairwise_interface_scores,
                chain_to_entity=chain_to_entity,
            )
        )

        ranked_df = (
            tmp_df.sort_values(
                by=["global_score", "interface_score"],
                ascending=False,
            )
            .reset_index(drop=True)
            .copy()
        )

        ranked_df["interface_text"] = ranked_df["model"].apply(
            lambda model_name: build_interface_text_for_model(
                model_name=model_name,
                modeldir=resolved_processed_modeldir,
                fastafile=fastafile,
                interface_methods=interface_methods,
                file_index=file_index,
                interface_group_cache=interface_group_cache,
                pairwise_interface_scores=pairwise_interface_scores,
                chain_to_entity=chain_to_entity,
                processed_chain_maps=processed_chain_maps,
            )
        )

        ranked_df = ranked_df[["model", "global_score", "interface_text"]]

        out_file = write_casp_qa_file(
            outputdir=outputdir,
            target_name=target_name,
            server_name=server_name,
            method_text=cfg["method"],
            ranked_df=ranked_df,
        )

        output_files[server_name] = out_file
        print(
            "[INFO] Generated %s prediction file: %s"
            % (server_name, out_file)
        )

    return output_files


# =========================================================
# Main
# =========================================================
def run(cmd):
    print("[CMD] %s" % " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Generate MULTICOM EMA predictions for a pool of complex models."
    )
    parser.add_argument("--fasta_path", required=True, help="FASTA file of the target complex.")
    parser.add_argument("--model_dir", required=True, help="Directory containing the model pool (PDB files).")
    parser.add_argument("--output_dir", required=True, help="Working/output directory.")
    parser.add_argument("--target", default=None, help="Target name for the QA files (default: FASTA file name).")
    parser.add_argument("--gate_dir", default=None,
                        help="GATE installation directory (contains inference_multimer.py). "
                             "Required unless gate_nonaf_summary.csv already exists in --output_dir.")
    parser.add_argument("--pairwise_mmalign_script", default=None,
                        help="MULTICOM4 pairwise_mmalign_run.py. Required unless multieva.csv already exists.")
    parser.add_argument("--mmalign_program", default=None,
                        help="MMalign binary. Required unless multieva.csv already exists.")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter for GATE/MULTICOM4 (default: the current one).")
    args = parser.parse_args()

    fasta_path = os.path.abspath(args.fasta_path)
    model_dir = os.path.abspath(args.model_dir)
    output_dir = os.path.abspath(args.output_dir)
    target = args.target or os.path.splitext(os.path.basename(fasta_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    # 1. GATE
    gate_summary = os.path.join(output_dir, "gate_nonaf_summary.csv")
    if os.path.exists(gate_summary):
        print("[INFO] Found %s, skipping GATE" % gate_summary)
    else:
        if not args.gate_dir:
            parser.error("--gate_dir is required to run GATE")
        run([args.python, os.path.join(args.gate_dir, "inference_multimer.py"),
             "--fasta_path", fasta_path,
             "--input_model_dir", model_dir,
             "--output_dir", output_dir])

    # 2. Pairwise MMalign (PSS_mmalign_raw)
    multieva_csv = os.path.join(output_dir, "multieva.csv")
    if os.path.exists(multieva_csv):
        print("[INFO] Found %s, skipping pairwise MMalign" % multieva_csv)
    else:
        if not (args.pairwise_mmalign_script and args.mmalign_program):
            parser.error("--pairwise_mmalign_script and --mmalign_program are required to run pairwise MMalign")
        run([args.python, args.pairwise_mmalign_script,
             "--indir", model_dir,
             "--workdir", os.path.join(output_dir, "multieva"),
             "--outfile", multieva_csv,
             "--mmalign_program", args.mmalign_program])

    # 3. Collect all scores into one table
    collect_predictions(output_dir)

    # 4. Per-group QA files
    output_files = generate_server_prediction_files(
        target_name=target,
        outputdir=output_dir,
        modeldir=model_dir,
        fastafile=fasta_path,
        all_predictions_csv=os.path.join(output_dir, "all_predictions_merged.csv"),
        processed_chain_mapping_dir=os.path.join(output_dir, "aligned_models_chain_mapping_json"),
    )

    print("\n[INFO] Predictions for %s:" % target)
    for server_name, path in output_files.items():
        print("  %-16s %s" % (server_name, path))


if __name__ == "__main__":
    main()
