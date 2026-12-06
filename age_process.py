import torch
from sklearn.model_selection import train_test_split
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from pathlib import Path
import argparse
import random
import pyarrow.feather as feather

from cpgpt.data.components.cpgpt_datasaver import CpGPTDataSaver
from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder
from cpgpt.data.components.illumina_methylation_prober import (
    IlluminaMethylationProber,
)

# ============================================================
# 1. ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Preprocess CpGCorpus and generate DNA embeddings."
)

parser.add_argument(
    "-n", "--names",
    type=str,
    nargs="+",
    required=True,
    help="DNA language model names."
)

#change this later
parser.add_argument(
    "--raw-dir",
    type=str,
    default="/scratch/ool2004/Computational Genomics/CpGPT/arrow",
)
#change this later
parser.add_argument(
    "--processed-dir",
    type=str,
    default="/scratch/ool2004/Computational Genomics/CpGPT/data/testing",
)

parser.add_argument(
    "--dependencies-dir",
    type=str,
    default="/scratch/ool2004/Computational Genomics/CpGPT/dependencies/human",
)

parser.add_argument(
    "--context-len",
    type=int,
    default=2001,
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=8,
)

parser.add_argument(
    "--num-workers",
    type=int,
    default=4,
)

args = parser.parse_args()

DNA_LLMs = args.names
CONTEXT_LEN = args.context_len

RAW_DIR = Path(args.raw_dir)
PROCESSED_ROOT = Path(args.processed_dir) 

LLM_DEPENDENCIES_DIR = Path(args.dependencies_dir)


DEPENDENCIES_DIR = "/scratch/ool2004/Computational Genomics/CpGPT/dependencies"
LLM_DEPENDENCIES_DIR = f"{DEPENDENCIES_DIR}/human"


ARROW_PATH = f"{RAW_DIR}/age_pred_20perc.arrow"

ARROW_DIR = RAW_DIR

SPLITS = ["train","val","test"]

with open(ARROW_PATH, "rb") as f:
    table = ipc.open_file(f).read_all()

df = table.to_pandas()

df["age_bin"] = pd.qcut(
    df["age"],
    q=10,
    labels=False,
    duplicates="drop"
)

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["age_bin"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["age_bin"],
    random_state=42
)

for name, split in [
    ("train", train_df),
    ("val", val_df),
    ("test", test_df)
]:
    split = split.drop(columns=["age_bin"])

    output_table = pa.Table.from_pandas(
        split,
        preserve_index=False
    )

    with pa.OSFile(f"{ARROW_DIR}/{name}.arrow", "wb") as sink:
        with ipc.new_file(sink, output_table.schema) as writer:
            writer.write_table(output_table)


# ============================================================
# 4. INITIALIZE EMBEDDING AND PROBE MAPPING
# ============================================================

print("Initializing DNA embedding infrastructure...")

embedder = DNALLMEmbedder(
    dependencies_dir=str(LLM_DEPENDENCIES_DIR),
)

# Validate that the requested model is supported by the
# current CpGPT implementation.
for DNA_LLM in DNA_LLMs:
    if DNA_LLM not in embedder.llm_embedding_size_dict:
        raise ValueError(
            f"Unsupported DNA model: {DNA_LLM}\n"
            f"Supported models: "
            f"{list(embedder.llm_embedding_size_dict.keys())}"
        )

prober = IlluminaMethylationProber(
    dependencies_dir=str(LLM_DEPENDENCIES_DIR),
    embedder=embedder,
)

all_locations = {}

for split in SPLITS:
    file_path = f"{ARROW_DIR}/{split}.arrow"
    split_processed_dir = PROCESSED_ROOT / "processed" / split

    datasaver = CpGPTDataSaver(
        data_paths=str(file_path),
        processed_dir=str(split_processed_dir),
        metadata_cols=["age"]
    )

    # Process all methylation datasets.
    datasaver.process_files(
        prober=prober,
        embedder=embedder,
    )
    for species, locations in datasaver.all_genomic_locations.items():
        all_locations.setdefault(species, set())

        all_locations[species].update(locations)

    print(f"Completed preprocessing for {split}.")

    for species, locations in datasaver.all_genomic_locations.items():
        print(f"{species}: {len(locations):,} genomic locations")



print("\n" + "=" * 60)
print("GENERATING DNA EMBEDDINGS")
print("=" * 60)


for species, locations in all_locations.items():

    locations = sorted(locations)

    if not locations:
        continue

    for DNA_LLM in DNA_LLMs:
        print(
            f"\nGenerating {DNA_LLM} embeddings for "
            f"{len(locations):,} unique loci in {species}"
        )

        print(f"Context length: {CONTEXT_LEN}")

        embedder.parse_dna_embeddings(
            genomic_locations=locations,
            species=species,
            dna_context_len=CONTEXT_LEN,
            dna_llm=DNA_LLM,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        print(f"Completed embeddings for {species}.")


# ============================================================
# 7. SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("CORPUS PREPARATION COMPLETED")
print("=" * 60)


for split in SPLITS:
    print(
        f"{split}: "
        f"{PROCESSED_ROOT / 'processed' / split}"
    )

print(
    "DNA embeddings:",
    LLM_DEPENDENCIES_DIR / "dna_embeddings"
)

for species, locations in all_locations.items():
    print(
        f"Total unique loci ({species}): "
        f"{len(locations):,}"
    )


