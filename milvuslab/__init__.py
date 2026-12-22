"""One codebase for the three environments of the Milvus lab (Wang et al., SIGMOD 2021).

    config        the environment's knobs (envs/<env>/config.toml, with the [smoke] overrides)
    data          SIFT vectors from their public home, the random attribute of §7.5, two-vector entities
    exact         exact top-k (the ground truth) and the recall of §7.1
    timing        paired wall-clock timing
    filtering     attribute filtering: strategies A to E (§4.1, Figure 14)
    multivector   multi-vector queries: vector fusion, NRA, iterative merging (§4.2, Figure 16)
    cpu           cache-aware blocked search (§3.2.1) and the SIMD levels (§3.2.2)
    hybrid        IVF_SQ8 on CPU, on GPU, and the hybrid SQ8H (§3.4, Figure 13)
    lsm           MemTable, segments, tiered merge, snapshots (§2.3, §5.2)
"""
