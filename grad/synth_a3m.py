# A synthetic 1024-row unpaired alignment per protein chain of a structure - the query and 1023 random variants, 25% of
# positions substituted - for timing, not for training (bench_train.sh's 1AON):
#   python3 grad/synth_a3m.py <entry.cif> <out dir> <job.json from make_of3_example.py>
import json
import os
import random
import sys
import gemmi

AA = "ACDEFGHIKLMNPQRSTVWY"


def is_peptide_entity(entity):
    if entity is None or entity.entity_type != gemmi.EntityType.Polymer:
        return False
    return entity.polymer_type in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)


def synth_a3m(cif_path, out_dir, job_path):
    st = gemmi.read_structure(cif_path)
    st.setup_entities()
    os.makedirs(out_dir, exist_ok=True)
    with open(job_path) as f:
        job = json.load(f)
    seqs = [next(iter(s.values()))["sequence"] for s in job["sequences"] if "protein" in s]
    subs = [sub.subchain_id() for ch in st[0] for sub in ch.subchains()
            if is_peptide_entity(st.get_entity_of(sub))]
    if len(subs) != len(seqs):
        raise SystemExit(f"protein subchain count mismatch: {len(subs)} in {cif_path} vs {len(seqs)} in {job_path}")
    rng = random.Random(0)
    for lab, q in zip(subs, seqs):
        with open(os.path.join(out_dir, f"{lab}.a3m"), "w") as f:
            f.write(f">query\n{q}\n")
            for r in range(1023):
                f.write(f">r{r}\n" + "".join(rng.choice(AA) if rng.random() < 0.25 else c for c in q) + "\n")
    print(len(subs), "chains")
    return subs


if __name__ == "__main__":
    synth_a3m(sys.argv[1], sys.argv[2], sys.argv[3])
