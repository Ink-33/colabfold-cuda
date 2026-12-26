#!/usr/bin/env python3
"""The native featuriser's batch (af3-featurise model.idx/bin) against colabfold-jax's (dump_af3_batch.py), field by
field, every value exactly.

    python3 dev/tools/af3/batch_parity.py <af3-featurise --no-weights dir> <dump.json> [--show=<field>|all]

The dump is LocalFold's js/tools/oracle/dump_af3_batch.py run against a colabfold-jax checkout (dev/af3.md, HelixFold3).
ref_pos is also compared frame-free (every live intra-token distance), which separates a conformer from its pose.

Per-token fields elementwise; per-atom fields on the dense token x 24 grid where either side's ref_mask is live;
the MSA as its live rows (query first), unpacked from msaPacked; the atom-layout gathers as the dense index each
LIVE flat query, key and token atom maps to (the two sides pad their subsets differently: jax to tokens*24/32, the
native port to its real atom count). Exit 1 on any difference.
"""
import json
import sys
import numpy as np


def read_bin(d):
    raw = np.fromfile(f"{d}/model.bin", dtype="<u4")
    out = {}
    with open(f"{d}/model.idx") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "m":
                out[p[1]] = float(p[2])
            else:
                off, n = int(p[2]), int(p[3])
                if off < 0 or n < 0 or off + n > len(raw):
                    raise ValueError(f"{p[1]}: slice [{off}, {off + n}) exceeds model.bin length {len(raw)}")
                a = raw[off:off + n]
                out[p[1]] = a.view(np.float32) if p[0] == "t" else a.view(np.int32)
    return out


def main():
    a = sys.argv[1:]
    show = next((x[7:] for x in a if x.startswith("--show=")), "")
    rtol = float(next((x[14:] for x in a if x.startswith("--ref-pos-tol=")), "0"))
    if not np.isfinite(rtol) or rtol < 0:
        print("--ref-pos-tol must be finite and non-negative")
        sys.exit(1)
    pos = [x for x in a if not x.startswith("--")]
    N = read_bin(pos[0])
    with open(pos[1]) as f:
        D = json.load(f)["inputs"]
    J = {k: np.asarray(v["data"], np.float64).reshape(v["shape"]) for k, v in D.items()}
    T = int(N["batch.tokens"])
    fails = []
    report = []

    def cmp(name, ours, theirs, tol=0.0, mask=None):
        ours = np.asarray(ours, np.float64)
        theirs = np.asarray(theirs, np.float64)
        if ours.size == theirs.size:
            ours = ours.reshape(theirs.shape)
        if ours.shape != theirs.shape:
            msg = f"{name}: shape {ours.shape} native, {theirs.shape} jax"
            report.append(f"DIFF {msg}")
            fails.append(msg)
            return
        nonfinite = (~np.isfinite(ours)) | (~np.isfinite(theirs))
        with np.errstate(invalid="ignore"):
            d = np.abs(ours - theirs)
        bad = nonfinite | (d > tol)
        if mask is not None:
            bad = np.where(mask, bad, False)
            d = np.where(mask, d, 0.0)
        n = int(bad.sum())
        max_d = float(d.max()) if d.size else 0.0
        report.append(f"{'ok  ' if n == 0 else 'DIFF'} {name}: {n} of {bad.size} differ (max {max_d:.3g})")
        if n:
            fails.append(name)
            if show in (name, "all"):
                idx = np.argwhere(bad)[:12]
                for i in idx:
                    print(f"   {name}{tuple(i)}: native {ours[tuple(i)]} jax {theirs[tuple(i)]}")

    if int(J["aatype"].shape[0]) != T:
        print(f"token count: native {T}, jax {J['aatype'].shape[0]}")
        sys.exit(1)
    for ours, theirs in [("aatype", "aatype"), ("features.asymId", "asym_id"), ("features.entityId", "entity_id"),
                         ("features.symId", "sym_id"), ("features.residueIndex", "residue_index"),
                         ("features.tokenIndex", "token_index"), ("seqMask", "seq_mask"),
                         ("isDna", "is_dna"), ("isRna", "is_rna"), ("isLigand", "is_ligand"),
                         ("deletionMean", "deletion_mean"), ("profile", "profile")]:
        if theirs not in J:
            continue
        key = f"batch.{ours}"
        if key not in N:
            report.append(f"MISS {theirs}: missing native {key}")
            fails.append(f"{theirs}: missing native {key}")
        else:
            cmp(theirs, N[key], J[theirs])
    # per-atom, dense grid
    dense = int(N["batch.dense"])
    if J["ref_mask"].shape != (T, dense):
        print(f"dense grid shape: native {(T, dense)}, jax {J['ref_mask'].shape}")
        sys.exit(1)
    ref_mask_n = np.asarray(N["batch.refMask"], np.float64)
    live = ((ref_mask_n.reshape(T, dense) > 0) | (J["ref_mask"] > 0)) if ref_mask_n.size == T * dense else (J["ref_mask"] > 0)
    for ours, theirs, w in [("refMask", "ref_mask", 1), ("refElement", "ref_element", 1), ("refCharge", "ref_charge", 1),
                            ("refAtomNameChars", "ref_atom_name_chars", 4), ("refSpaceUid", "ref_space_uid", 1),
                            ("predDenseAtomMask", "pred_dense_atom_mask", 1), ("refPos", "ref_pos", 3)]:
        m = None if theirs in ("ref_mask", "pred_dense_atom_mask") else (live if w == 1 else np.repeat(live[..., None], w, -1))
        th = J[theirs]
        o = np.asarray(N[f"batch.{ours}"], np.float64)
        if o.size == th.size:
            o = o.reshape(th.shape)
        if theirs == "ref_space_uid" and o.shape == th.shape:
            # a partition: same space <=> same label, labels arbitrary
            def canon(x):
                lab, out = {}, np.zeros_like(x)
                for i, v in np.ndenumerate(x):
                    if live[i]:
                        out[i] = v if not np.isfinite(v) else lab.setdefault(v, len(lab))
                return out
            o, th = canon(o), canon(th)
        cmp(theirs, o, th, tol=rtol if theirs == "ref_pos" else 0.0, mask=m)
    # ref_pos frame-free: every live intra-token pairwise distance
    o = np.asarray(N["batch.refPos"], np.float64)
    th = J["ref_pos"]
    if o.size == T * dense * 3 and th.shape == (T, dense, 3):
        o = o.reshape(T, dense, 3)
        worst = 0.0
        nonfinite_dist = False
        for t in range(T):
            m = live[t]
            if m.sum() < 2:
                continue
            do = np.linalg.norm(o[t][m][:, None] - o[t][m][None], axis=-1)
            dj = np.linalg.norm(th[t][m][:, None] - th[t][m][None], axis=-1)
            if not (np.isfinite(do).all() and np.isfinite(dj).all()):
                nonfinite_dist = True
                worst = float("nan")
                continue
            diff = float(np.abs(do - dj).max())
            if not np.isfinite(diff):
                nonfinite_dist = True
                worst = float("nan")
            elif not nonfinite_dist and diff > worst:
                worst = diff
        report.append(f"     ref_pos intra-token distances: worst {worst:.3g} A apart (a rotation/translation is invisible here)")
        if nonfinite_dist:
            fails.append("ref_pos_distances")
    # MSA
    packed = np.asarray(N["batch.msaPacked"]).reshape(-1, T)
    # The trunk reads the pool depth from batch.sequences. batch.numMsa caps a draw.
    if "batch.sequences" in N and N["batch.sequences"] != packed.shape[0]:
        report.append(f"DIFF batch.sequences: {N['batch.sequences']:g} declared, {packed.shape[0]} packed rows")
        fails.append("batch.sequences")
    nm = {"msa": packed & 0xff, "del": (packed >> 8) & 0xff, "mask": (packed >> 16) & 1}
    nm["msa"] = np.where(nm["msa"] > 127, nm["msa"] - 256, nm["msa"])
    jl = J["msa_mask"].any(-1)
    jmsa, jdel, jmask = J["msa"][jl], J["deletion_matrix"][jl], J["msa_mask"][jl]
    report.append(f"     msa rows: native {packed.shape[0]}, jax {int(jl.sum())} live (of {J['msa'].shape[0]})")
    if packed.shape[0] != jmsa.shape[0]:
        fails.append("msa rows")
    else:
        cmp("msa", nm["msa"], jmsa)
        cmp("deletion_matrix", nm["del"], jdel)
        cmp("msa_mask", nm["mask"], jmask)
    # gathers: the dense index each live slot maps to, in order
    def live_list(prefix_n, name_j):
        oi = np.asarray(N[f"batch.{prefix_n}.indices"]); om = np.asarray(N[f"batch.{prefix_n}.mask"])
        ji = J[f"{name_j}:gather_idxs"].ravel(); jm = J[f"{name_j}:gather_mask"].ravel()
        return oi, om, ji, jm
    for prefix_n, name_j, per in [("tokenAtomsToQueries", "token_atoms_to_queries", 32),
                                  ("tokensToQueries", "tokens_to_queries", 32),
                                  ("queriesToKeys", "queries_to_keys", 128), ("tokensToKeys", "tokens_to_keys", 128)]:
        oi, om, ji, jm = live_list(prefix_n, name_j)
        n_sub = int(N["batch.subsets"])
        # Padding may differ across implementations, but each mask needs its own indices.
        if oi.size != n_sub * per or om.size != oi.size or ji.size != jm.size or ji.size % per:
            print(f"DIFF {name_j}: shape native {oi.shape}/{om.shape}, jax {ji.shape}/{jm.shape}")
            sys.exit(1)
        o2, j2 = oi.reshape(n_sub, per), ji.reshape(-1, per)
        om2, jm2 = om.reshape(n_sub, per), jm.reshape(-1, per)
        # the subsets with any live slot on either side must agree, and the rest must be dead
        k = max(n_sub, j2.shape[0])
        bad = 0
        first = None
        qlive = [False] * k
        qa = np.asarray(N["batch.tokenAtomsToQueries.mask"]).reshape(n_sub, 32)
        qb = J["token_atoms_to_queries:gather_mask"].reshape(-1, 32)
        for s in range(k):
            qlive[s] = (s < n_sub and qa[s].any()) or (s < qb.shape[0] and qb[s].any())
        for s in range(k):
            if per == 128 and not qlive[s]:
                continue    # keys of a subset with no live query are read by nothing
            a_i = o2[s] if s < n_sub else np.zeros(per); a_m = om2[s] if s < n_sub else np.zeros(per)
            b_i = j2[s] if s < j2.shape[0] else np.zeros(per); b_m = jm2[s] if s < j2.shape[0] else np.zeros(per)
            diff = ((~np.isfinite(a_m)) | (~np.isfinite(b_m)) | (a_m != b_m)
                    | ((a_m > 0) & ((~np.isfinite(a_i)) | (~np.isfinite(b_i)) | (a_i != b_i))))
            if diff.any():
                bad += int(diff.sum())
                first = first or (s, int(np.argmax(diff)), a_i[np.argmax(diff)], a_m[np.argmax(diff)], b_i[np.argmax(diff)], b_m[np.argmax(diff)])
        report.append(f"{'ok  ' if bad == 0 else 'DIFF'} {name_j}: {bad} live slots differ" + (f" (first subset {first[0]} slot {first[1]}: native {first[2]}/{first[3]} jax {first[4]}/{first[5]})" if first else ""))
        if bad:
            fails.append(name_j)
    for prefix_n, name_j in [("queriesToTokenAtoms", "queries_to_token_atoms"), ("tokenAtomsToPseudoBeta", "token_atoms_to_pseudo_beta")]:
        # these index the FLAT query layout: compare masks, and indices where live (flat positions agree when the
        # queries layout does - checked above)
        oi, om, ji, jm = live_list(prefix_n, name_j)
        if oi.shape != om.shape or ji.shape != jm.shape or om.shape != jm.shape:
            msg = f"{name_j}: shape native {oi.shape}/{om.shape}, jax {ji.shape}/{jm.shape}"
            report.append(f"DIFF {msg}")
            fails.append(msg)
            continue
        diff = ((~np.isfinite(om)) | (~np.isfinite(jm)) | (om != jm)
                | ((om > 0) & ((~np.isfinite(oi)) | (~np.isfinite(ji)) | (oi != ji))))
        report.append(f"{'ok  ' if not diff.any() else 'DIFF'} {name_j}: {int(diff.sum())} of {diff.size} differ")
        if diff.any():
            fails.append(name_j)
            if show in (name_j, "all"):
                for i in np.flatnonzero(diff)[:10]:
                    print(f"   {name_j}[{i}]: native {oi[i]}/{om[i]} jax {ji[i]}/{jm[i]}")
    # templates
    if "template_aatype" in J:
        j_tmpl = J["template_aatype"]
        n_jax = int(j_tmpl.shape[0])

        def template_count(key, default):
            value = N.get(key, default)
            if not np.isscalar(value) or not np.isfinite(value) or value < 0 or value % 1 != 0:
                print(f"DIFF template_aatype: {key} must be a finite non-negative integer, got {value}")
                sys.exit(1)
            return int(value)

        slots = template_count("template.templates", 0)
        # Check the reference shape before allocating padding or repeated rows.
        if slots > n_jax:
            print(f"DIFF template_aatype: shape requires {slots} native slots, jax has {n_jax}")
            sys.exit(1)
        n_passes = template_count("template.passes", n_jax)
        rows = []
        found = False
        bad_tmpl = False
        for s in range(n_passes):
            t = N.get(f"template.{s}.aatype")
            repeat_key = f"template.{s}.repeat"
            rep = template_count(repeat_key, 1)
            if t is None:
                # An explicitly declared, active pass cannot be supplied by zero padding.
                if rep and ("template.passes" in N or repeat_key in N):
                    msg = f"template_aatype: missing native template.{s}.aatype"
                    report.append(f"MISS {msg}")
                    fails.append(msg)
                    bad_tmpl = True
                    break
                continue
            found = True
            arr = np.asarray(t, np.float64)
            if arr.shape != (T,):
                msg = f"template_aatype: slot {s} shape {arr.shape} native, expected {(T,)}"
                report.append(f"DIFF {msg}")
                fails.append(msg)
                bad_tmpl = True
                break
            if len(rows) + rep > n_jax:
                print(f"DIFF template_aatype: shape exceeds {n_jax} jax rows at {repeat_key}={rep}")
                sys.exit(1)
            rows += [arr] * rep
        if not bad_tmpl:
            if not found:
                if n_jax == 0:
                    cmp("template_aatype", np.zeros((0, T)), j_tmpl)
                else:
                    report.append("MISS template_aatype: missing native template.*.aatype")
                    fails.append("template_aatype: missing native template.*.aatype")
            else:
                if len(rows) < slots:
                    rows += [np.zeros(T)] * (slots - len(rows))
                ours = np.stack(rows) if rows else np.zeros((0, T))
                cmp("template_aatype", ours, j_tmpl)
    for r in report:
        print(r)
    print(f"{len(fails)} fields differ" if fails else "every compared field identical")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
