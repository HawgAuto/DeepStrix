import subprocess, re, sys, tempfile, os, shutil, glob

bin_path = sys.argv[1] if len(sys.argv) > 1 else "./build/ops.hsaco"
dump_pat = sys.argv[2] if len(sys.argv) > 2 else None

# Locate llvm tools: $ROCM_LLVM_BIN override, then common ROCm layouts.
# The llvm bin dir moved between ROCm releases (10.0: $ROCM_PATH/core-10.0/
# lib/llvm/bin, 10.1+: $ROCM_PATH/lib/llvm/bin), so hardcoding it breaks
# `make audit` on newer installs.
def _find_tool(name):
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    candidates = []
    if os.environ.get("ROCM_LLVM_BIN"):
        candidates.append(os.path.join(os.environ["ROCM_LLVM_BIN"], name))
    candidates += [
        f"{rocm}/lib/llvm/bin/{name}",
        f"{rocm}/llvm/bin/{name}",
    ]
    candidates += sorted(glob.glob(f"{rocm}/core-*/lib/llvm/bin/{name}"), reverse=True)
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    found = shutil.which(name)
    if found:
        return found
    sys.exit(f"error: {name} not found; set ROCM_LLVM_BIN or ROCM_PATH")

objdump = _find_tool("llvm-objdump")
readelf = _find_tool("llvm-readelf")

# Extract .hip_fatbin section and find embedded AMDGPU ELF(s)
with open(bin_path, "rb") as f:
    data = f.read()

# Find all AMDGPU ELFs (magic \x7fELF, e_machine == 224 = 0xe0 at offset 18)
offs = []
idx = 0
while True:
    i = data.find(b"\x7fELF", idx)
    if i < 0: break
    if i + 20 < len(data) and data[i+18] == 0xe0 and data[i+19] == 0x00:
        offs.append(i)
    idx = i + 4

def get(b, pat):
    m = re.search(pat, b)
    return m.group(1) if m else "?"

keys = ["k_mxfp4_wmma_gemm", "k_fp8_wmma_gemm", "k_mxfp4_gemvILi1", "k_mxfp4_gemvILi6",
        "k_mxfp4_batch_w1w3", "k_mxfp4_batch_w2", "k_fp8_grouped_wo_aILi1", "k_fp8_grouped_wo_aILi6",
        "k_swiglu_actquant", "k_fp8_gemvILi1", "k_fp8_gemvILi6"]

print(f"Found {len(offs)} AMDGPU device ELFs in {bin_path}")
tot_k = bad_w = bad_sp = bad_priv = bad_scr = bad_div = 0
for ei, off in enumerate(offs):
    # Estimate size until next __CLANG_OFFLOAD_BUNDLE__ or EOF
    nxt = data.find(b"__CLANG_OFFLOAD_BUNDLE__", off + 4)
    chunk = data[off:nxt] if nxt > 0 else data[off:]
    tmp = f"/tmp/dev_elf_{ei}.hsaco"
    with open(tmp, "wb") as tf:
        tf.write(chunk)
    note = subprocess.check_output([readelf, "-n", tmp], text=True, errors="ignore")
    out = subprocess.check_output([objdump, "-d", "--mcpu=gfx1151", tmp], text=True, errors="ignore")
    bad_scr += out.count("scratch_")
    bad_div += out.count("v_div_")
    if dump_pat == "--summary":
        cur_k = ""
        for line in out.splitlines():
            if line.endswith(">:"): cur_k = line
            elif "scratch_" in line or "v_div_" in line:
                print(f"BAD_OP {cur_k[:68]} -> {line.strip()[:56]}")
    ksec = note.split("amdhsa.kernels:")[1] if "amdhsa.kernels:" in note else note
    for b in re.split(r"\n  - ", ksec)[1:]:
        nm = get(b, r"\.name:\s*(\S+)")
        if nm == "?":
            continue
        tot_k += 1
        vg = get(b, r"\.vgpr_count:\s*(\d+)")
        sg = get(b, r"\.sgpr_count:\s*(\d+)")
        vs = get(b, r"\.vgpr_spill_count:\s*(\d+)")
        ss = get(b, r"\.sgpr_spill_count:\s*(\d+)")
        ld = get(b, r"\.group_segment_fixed_size:\s*(\d+)")
        pr = get(b, r"\.private_segment_fixed_size:\s*(\d+)")
        wf = get(b, r"\.wavefront_size:\s*(\d+)")
        if wf != "32": bad_w += 1; print(f"BAD_W64: {nm} w={wf}")
        if (vs.isdigit() and int(vs) > 0) or (ss.isdigit() and int(ss) > 0):
            bad_sp += 1; print(f"BAD_SPILL: {nm} vsp={vs} ssp={ss}")
        if pr.isdigit() and int(pr) > 0:
            bad_priv += 1; print(f"BAD_PRIV: {nm} priv={pr}")
        if dump_pat != "--summary" and any(k in nm for k in keys):
            print(f"META {nm[:72]:72s} vgpr={vg:>3s} sgpr={sg:>3s} vsp={vs:>2s} ssp={ss:>2s} priv={pr:>3s} lds={ld:>5s} w={wf}")
    if dump_pat != "--summary":
        cur = None
        counts = {}
        for line in out.splitlines():
            if line.endswith(">:"):
                cur = line
                if any(k in cur for k in keys):
                    counts[cur] = {"wmma":0,"dual_dot2":0,"dot2":0,"perm":0,"mov":0,"ds_load":0,"ds_store":0,"scratch":0,"div":0,"tot":0}
                else:
                    cur = None
            elif cur is not None:
                counts[cur]["tot"] += 1
                if "v_wmma_" in line: counts[cur]["wmma"] += 1
                if "v_dual_dot2acc" in line: counts[cur]["dual_dot2"] += 1
                elif "v_dot2_" in line: counts[cur]["dot2"] += 1
                if "v_perm_b32" in line: counts[cur]["perm"] += 1
                if "v_mov_b32" in line or "v_dual_mov_b32" in line: counts[cur]["mov"] += 1
                if "ds_load" in line: counts[cur]["ds_load"] += 1
                if "ds_store" in line: counts[cur]["ds_store"] += 1
                if "scratch_" in line: counts[cur]["scratch"] += 1
                if "v_div" in line: counts[cur]["div"] += 1
        for k, v in counts.items():
            print(f"ISA  {k[:72]:72s} {v}")
        if dump_pat:
            in_fn = False
            cnt = 0
            for line in out.splitlines():
                if line.endswith(">:"):
                    in_fn = (dump_pat in line)
                    if in_fn:
                        print(f"\n=== DUMP {line} ===")
                        cnt = 0
                    continue
                if in_fn:
                    if cnt < 160:
                        print(line)
                    cnt += 1
    os.remove(tmp)
print(f"AUDIT_SUMMARY: kernels={tot_k} w64={bad_w} spills={bad_sp} priv={bad_priv} scratch_ops={bad_scr} v_div_ops={bad_div}")
