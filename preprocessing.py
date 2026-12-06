
"""
Prepare CpGCorpus and generate DNA embeddings for each split.

1. Discover GSE/GPL beta-value Arrow files.
2. Process methylation matrices with CpGPTDataSaver.
3. Collect unique genomic locations across all splits.
4. Generate DNA embeddings for each species.
5. Save processed data and embeddings for CpGPT pretraining.
"""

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

parser.add_argument(
    "--max-gse",
    type=int,
    default=6,
    help="Maximum number of GSE studies to process per split."
)

#change this later
parser.add_argument(
    "--raw-dir",
    type=str,
    default="/mnt/cpgpt/shared/cpgcorpus/raw",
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

parser.add_argument(
    "--beta-source",
    choices=["qcdpb", "gse", "auto"],
    default="auto",
    help="Which beta-value file to use. Auto prefers QCDPB.",
)

args = parser.parse_args()


# ============================================================
# 2. CONFIGURATION
# ============================================================

DNA_LLMs = args.names
CONTEXT_LEN = args.context_len

RAW_DIR = Path(args.raw_dir)
PROCESSED_ROOT = Path(args.processed_dir) 

LLM_DEPENDENCIES_DIR = Path(args.dependencies_dir)
#might need to change this later
SPLITS = ["train", "test"]


# ============================================================
# 3. DISCOVER DATASETS
# ============================================================

def discover_datasets(split_dir, max_gse=6, beta_source="auto"):
    """
    Discover one beta-value Arrow file per GSE/GPL combination.

    Preference:
        auto  -> QCDPB, otherwise gse_betas
        qcdpb -> QCDPB only
        gse   -> gse_betas only
    """

    datasets = []

    gse_dirs = sorted(split_dir.glob("GSE*"))

    print(f"Found {len(gse_dirs)} GSE directories.")


    # Randomly select GSE studies
    rng = random.Random(42)

    if len(gse_dirs) > max_gse:
        gse_dirs = rng.sample(gse_dirs, max_gse)

    print(f"Selected {len(gse_dirs)} GSE studies:")
    total_samples = 0
    for gse_dir in gse_dirs:
        #print(f" {gse_dir.name}")

        for gpl_dir in sorted(gse_dir.glob("GPL*")):

            beta_dir = gpl_dir / "betas"

            qcdpb = beta_dir / "QCDPB.arrow"
            gse_betas = beta_dir / "gse_betas.arrow"

            if beta_source == "qcdpb":
                selected = qcdpb if qcdpb.exists() else None

            elif beta_source == "gse":
                selected = gse_betas if gse_betas.exists() else None

            else:
                if qcdpb.exists():
                    selected = qcdpb
                elif gse_betas.exists():
                    selected = gse_betas
                else:
                    selected = None

            if selected is not None:
                datasets.append(selected)
                table = feather.read_table(selected)

                # Assuming rows = samples
                n_samples = table.num_rows

                total_samples += n_samples


    print(f"Total samples across selected datasets: {total_samples}")
    print("=" * 45)
    return datasets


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


# ============================================================
# 5. PROCESS EACH DATA SPLIT
# ============================================================

# Store unique genomic locations across all splits.
all_locations = {}

for split in SPLITS:

    print("\n" + "=" * 60)
    print(f"PROCESSING SPLIT: {split}")
    print("=" * 60)

    split_raw_dir = RAW_DIR / split

    split_processed_dir = PROCESSED_ROOT / "processed" / split

    if not split_raw_dir.exists():
        raise FileNotFoundError(
            f"Missing split directory: {split_raw_dir}"
        )

    # Discover GSE/GPL beta files.
    if split == "train":
        data_paths = discover_datasets(
        split_raw_dir,
        max_gse=args.max_gse,
        beta_source=args.beta_source,)

    else:
        z = args.max_gse // 10
        data_paths = discover_datasets(
                split_raw_dir,
                max_gse=z,
                beta_source=args.beta_source)

    if split == "train":
        print("Doing validation dataset.")
        split_processed_val = PROCESSED_ROOT / "processed" / "val"
        split_index = len(data_paths) // 10
        val_paths = data_paths[:split_index]
        data_paths = data_paths[split_index:]



    if not data_paths:
        raise RuntimeError(
            f"No beta files found in {split_raw_dir}"
        )

    # Initialize data saver.
    datasaver = CpGPTDataSaver(
        data_paths=[str(path) for path in data_paths],
        processed_dir=str(split_processed_dir),
    )

    # Process all methylation datasets.
    datasaver.process_files(
        prober=prober,
        embedder=embedder,
    )

    if split == "train":
        valsaver = CpGPTDataSaver(
        data_paths=[str(path) for path in val_paths],
        processed_dir=str(split_processed_val),)

        valsaver.process_files(
        prober=prober,
        embedder=embedder,
    )

        

    # Collect genomic locations for later embedding generation.
    for species, locations in datasaver.all_genomic_locations.items():

        all_locations.setdefault(species, set())

        all_locations[species].update(locations)

    if split == "train":
        for species, locations in valsaver.all_genomic_locations.items():
            all_locations.setdefault(species, set())
            all_locations[species].update(locations)


    print(f"Completed preprocessing for {split}.")

    for species, locations in datasaver.all_genomic_locations.items():
        print(f"{species}: {len(locations):,} genomic locations")


# ============================================================
# 6. GENERATE DNA EMBEDDINGS
# ============================================================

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
