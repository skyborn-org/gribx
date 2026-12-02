/* ==========================================================================
   gribx v0.1.0 Docs — Theme Toggle, Bilingual EN/中文,
   Auto-Cycling Split Hero Stage, Marquee, Sliding Tabs & Scroll Reveals
   ========================================================================== */

(function () {
  'use strict';

  var I18N = {
    en: {
      'nav.why': 'Why gribx',
      'nav.architecture': 'Architecture',
      'nav.quickstart': 'Quick Start',
      'nav.benchmarks': 'Benchmarks',
      'nav.faq': 'FAQ',
      'theme.dark': 'Dark',
      'theme.light': 'Light',
      'hero.kicker': 'PURE-RUST GRIB1 / GRIB2 ENGINE · V0.1.0',
      'hero.title': 'Decode weather fields at <em>wavefront</em> speed.',
      'hero.subtitle': 'Pure-Rust GRIB1/GRIB2 decoding core, embedded ecCodes 2.50.0 GXRG registry, and lock-free xarray backend—with zero libeccodes runtime dependencies and zero .idx sidecar files.',
      'hero.ctaPrimary': 'Quick Start',
      'hero.ctaGithub': 'GitHub ↗',
      'hero.caption': 'Zero libeccodes · Zero .idx locks · Direct-to-NumPy · macOS · Linux · Windows',
      'stage.p1': 'xarray Engine',
      'stage.p2': 'FullPos N320+SH',
      'stage.p3': 'GribIndex Batch',
      'stage.p4': 'Fallback & Recovery',
      'stage.auto': 'Auto-cycling · hover to pause',
      'stage.paused': 'Paused',
      'why.kicker': '01 / Why gribx',
      'why.title': 'Built for HPC & cloud arrays, minus C lock contention.',
      'why.lead': 'Replaces C library installs, ECCODES_LOCK bottlenecks, and sidecar .idx files with pure-Rust mmap scanning and Rayon SIMD decoding.',
      'cell.c1Title': 'Zero libeccodes Runtime',
      'cell.c1Desc': 'Ships an embedded 274 KiB zstd-compressed ecCodes 2.50.0 GXRG registry inside a self-contained wheel requiring only numpy and xarray.',
      'cell.c2Title': 'Zero .idx & Lock-Free',
      'cell.c2Desc': 'Scans GRIB1/GRIB2 headers directly over read-only mmap (MADV_RANDOM) with zero disk sidecars and lock-free Rayon parallelism.',
      'cell.c3Title': 'Bit-Exact WMO Parity',
      'cell.c3Desc': 'Verified max_abs = 0.0 across 3.63 GiB ERA5 L137 fields, GRIB1 second-order variants, CCSDS/AEC, PNG, JPEG2000, and spherical harmonics.',
      'cell.c4Title': 'Wavefront Low-RSS Control',
      'cell.c4Desc': 'Decodes directly into preallocated NumPy arrays via 48 MiB wavefronts and releases consumed mmap pages with interior MADV_DONTNEED.',
      'cell.c5Title': 'Strict Precision Guard',
      'cell.c5Desc': 'Never truncates >24-bit JPEG2000 fields silently—raises PrecisionLimitError or routes cleanly to opt-in fallback="eccodes".',
      'cell.c6Title': 'Overlay & Recovery Ready',
      'cell.c6Desc': 'Supports custom definitions_path overlays, prefer_local tables, and corrupted-message recovery via errors="ignore" or skip_corrupted=True.',
      'arch.kicker': '02 / Architecture & Formats',
      'arch.title': 'Four-crate pipeline, full WMO coverage.',
      'arch.lead': 'From read-only mmap section indexing to compiled GXRG metadata resolution and Rayon wavefront NumPy output.',
      'mat.packTitle': 'Supported Packing Templates',
      'mat.colEdition': 'Edition',
      'mat.colTemplate': 'Template / Type',
      'mat.colStatus': 'Support',
      'mat.projTitle': 'Supported Grid Projections',
      'mat.colGrid': 'gridType',
      'mat.colScope': 'Geometry & Coordinates',
      'qs.kicker': '03 / Installation & Quick Start',
      'qs.title': 'Drop-in xarray or raw Rust speed.',
      'qs.lead': 'Use standard xarray engine="gribx", multi-grid open_datasets, or direct GribIndex zero-copy batch decoding.',
      'rtab.xarray': 'xarray Engine',
      'rtab.fullpos': 'FullPos N320+SH',
      'rtab.batch': 'GribIndex Batch',
      'rtab.fallback': 'Fallback & Overlays',
      'inst.title': 'Install gribx',
      'inst.desc': 'Self-contained wheels depend only on numpy and xarray. Add the optional eccodes extra only when needed for exotic templates.',
      'inst.cfgTitle': 'Custom Tables & Versioning',
      'inst.cfgDesc': 'Overlay local ecCodes definition trees at runtime without rebuilding the embedded GXRG registry.',
      'inst.defs': 'Pass <code>definitions_path=["/path/to/defs"]</code> and <code>prefer_local=True</code> to <code>xr.open_dataset</code> or <code>GribIndex.open</code>.',
      'inst.fb': 'Opt-in per dataset when encountering <code>PrecisionLimitError</code> (<code>bpv &gt; 24</code>) or unsupported experimental templates.',
      'inst.ver': '<code>[workspace.package].version</code> in <code>Cargo.toml</code> drives all 4 crates, wheel metadata, and <code>gribx.__version__</code>.',
      'bench.kicker': '04 / Verified Benchmarks',
      'bench.title': 'ERA5 L137 Benchmarks (465 MiB → 3.63 GiB).',
      'bench.lead': 'Measured on real ERA5 model-level GRIB files comparing gribx against cfgrib (cold/warm .idx) and eccodes C loops.',
      'bstat.s1Label': 'Peak open_datasets Speedup',
      'bstat.s1Sub': '2.609 s vs cfgrib cold 99.847 s (8h, 3.63 GiB)',
      'bstat.s2Label': 'FullPos Decode Speedup',
      'bstat.s2Sub': '0.122 s vs cfgrib 4.116 s (raw C loop 22.3×)',
      'bstat.s3Label': 'RSS Overhead at 3.63 GiB',
      'bstat.s3Sub': '7615.9 MiB RSS over 7424.4 MiB NumPy array',
      'bstat.s4Label': 'Max Absolute Error',
      'bstat.s4Sub': 'Bit-exact parity across every tested variable',
      'bench.note': 'Hardware: 26-core Intel Xeon Gold 5320 (Linux x86_64, RAYON_NUM_THREADS=26) · Dataset: ERA5 L137 full model levels (1h = 549 msgs, 4h = 2,196 msgs, 8h = 4,392 msgs). Zero .idx files created by gribx.',
      'btab.workload': 'ERA5 L137 Workload',
      'btab.gribx': 'gribx (zero .idx)',
      'btab.cold': 'cfgrib (cold)',
      'btab.warm': 'cfgrib (warm .idx)',
      'btab.speedup': 'Speedup & Peak RSS',
      'btab.parity': 'max_abs',
      'faq.kicker': '05 / Troubleshooting & FAQ',
      'faq.title': 'Operational edge cases, cleanly handled.',
      'faq.lead': 'Recovery flags, precision limits, indexless behavior, and Read the Docs deployment.',
      'faq.listTitle': 'Frequently Asked Questions',
      'faq.q1': 'How do I handle truncated or corrupted GRIB messages?',
      'faq.a1': 'Pass <code>backend_kwargs={"errors": "ignore"}</code> to <code>xr.open_dataset</code>, or <code>skip_corrupted=True</code> to <code>GribIndex.open</code>. Skipped byte offsets remain inspectable via <code>idx.skipped_offsets</code>.',
      'faq.q2': 'Why are no .idx sidecar files created?',
      'faq.a2': '<code>gribx</code> scans section headers directly in memory over read-only <code>mmap</code>. Passing <code>indexpath=""</code> is accepted as a no-op for <code>cfgrib</code> drop-in compatibility.',
      'faq.q3': 'Why did JPEG2000 raise PrecisionLimitError?',
      'faq.a3': 'Our pure-Rust J2K decoder (<code>hayro-jpeg2000</code>) uses 24-bit float precision (Pitfall #6 guard). Fields with <code>bits_per_value &gt; 24</code> fail loudly instead of silently losing bits; install <code>gribx[eccodes]</code> and pass <code>fallback="eccodes"</code>.',
      'faq.q4': 'How is package versioning synchronized?',
      'faq.a4': '<code>[workspace.package].version</code> in <code>Cargo.toml</code> is the single source of truth for all 4 Rust crates, <code>pyproject.toml</code> (<code>dynamic = ["version"]</code>), and <code>gribx.__version__</code>.',
      'faq.deployTitle': 'Documentation & Static Hosting',
      'faq.deployDesc': 'This static site ships directly from <code>docs/</code> with zero Node.js or Sphinx build steps.',
      'faq.rtd': '<code>.readthedocs.yaml</code> copies <code>docs/.</code> into <code>$READTHEDOCS_OUTPUT/html/</code> and validates <code>index.html</code> and <code>assets/gribx-logo.svg</code>.',
      'faq.arch': 'See <code>ARCHITECTURE.md</code> for the 4-crate Rust layout (<code>gribx-defc</code>, <code>gribx-registry</code>, <code>gribx-core</code>, <code>gribx-py</code>) and Python xarray bridge.',
      'faq.contrib': 'See <code>CONTRIBUTING.md</code> for Zero-SSD RAM-disk builds (<code>./tools/with_ramdisk.sh</code>) and <code>SECURITY.md</code> for private vulnerability reporting.',
      'footer.copy': 'gribx v0.1.0 · Apache-2.0 · Pure-Rust GRIB1/GRIB2 Engine',
      'footer.top': 'Top ↑',
      'btn.copy': 'Copy',
      'btn.copied': 'Copied'
    },
    zh: {
      'nav.why': '核心优势',
      'nav.architecture': '架构与格式',
      'nav.quickstart': '快速开始',
      'nav.benchmarks': '性能实测',
      'nav.faq': '常见问题',
      'theme.dark': '暗色',
      'theme.light': '亮色',
      'hero.kicker': '纯 RUST GRIB1 / GRIB2 解码引擎 · V0.1.0',
      'hero.title': '以<em>波前级</em>吞吐，零锁解码气象场。',
      'hero.subtitle': '纯 Rust GRIB1/GRIB2 解码核心、内嵌 ecCodes 2.50.0 GXRG 注册表与无锁 xarray 后端——零 libeccodes 运行时依赖、零 .idx 磁盘索引文件。',
      'hero.ctaPrimary': '快速开始',
      'hero.ctaGithub': 'GitHub ↗',
      'hero.caption': '零 libeccodes · 零 .idx 锁竞争 · 直写 NumPy · macOS · Linux · Windows',
      'stage.p1': 'xarray 引擎',
      'stage.p2': 'FullPos 混合网格',
      'stage.p3': 'GribIndex 批解码',
      'stage.p4': '回退与容错恢复',
      'stage.auto': '自动轮播 · 悬停暂停',
      'stage.paused': '已暂停',
      'why.kicker': '01 / 核心优势',
      'why.title': '专为超算与大数组而生，告别 C 库锁竞争。',
      'why.lead': '以纯 Rust 只读 mmap 扫描与 Rayon SIMD 并行解码，彻底替代繁重的 C 库依赖、ECCODES_LOCK 争用与 .idx 附属文件。',
      'cell.c1Title': '零 libeccodes 运行时',
      'cell.c1Desc': '内置 274 KiB zstd 压缩的 ecCodes 2.50.0 GXRG 概念表，Wheel 安装包仅依赖 numpy 与 xarray。',
      'cell.c2Title': '零 .idx 与全无锁',
      'cell.c2Desc': '基于只读 mmap（MADV_RANDOM）直接扫描消息段偏移，不落盘任何 .idx 文件，Rayon 多核无锁并行。',
      'cell.c3Title': 'WMO 比特级精确一致',
      'cell.c3Desc': '实测 3.63 GiB ERA5 L137 误差 max_abs = 0.0，覆盖 GRIB1 四种二阶打包、CCSDS/AEC、PNG、JPEG2000 与球谐谱。',
      'cell.c4Title': '波前低 RSS 内存控制',
      'cell.c4Desc': '48 MiB 波前直写预分配 NumPy 内存，已消费的 mmap 页通过页对齐内区间 MADV_DONTNEED 及时归还 OS。',
      'cell.c5Title': '严格精度守卫',
      'cell.c5Desc': '绝不静默截断 >24 位 JPEG2000 数据：立即抛出 PrecisionLimitError，或显式开启 fallback="eccodes"。',
      'cell.c6Title': '自定义定义表与容错',
      'cell.c6Desc': '支持运行时 definitions_path 叠加、prefer_local，以及 errors="ignore" / skip_corrupted=True 损坏消息恢复。',
      'arch.kicker': '02 / 架构与格式',
      'arch.title': '四 Crate 流水线，完整 WMO 格式覆盖。',
      'arch.lead': '从只读 mmap 段落扫描到编译态 GXRG 元数据解析，再到 Rayon 波前直写 NumPy。',
      'mat.packTitle': '支持的打包模板（Packing Templates）',
      'mat.colEdition': '版本',
      'mat.colTemplate': '模板 / 类型',
      'mat.colStatus': '支持状态',
      'mat.projTitle': '支持的网格投影（Projections）',
      'mat.colGrid': 'gridType',
      'mat.colScope': '几何与坐标映射',
      'qs.kicker': '03 / 安装与快速开始',
      'qs.title': '无缝兼容 xarray，亦可直连 Rust 批解码。',
      'qs.lead': '支持标准 xr.open_dataset(..., engine="gribx")、多网格 open_datasets 与底层 GribIndex.decode_batch。',
      'rtab.xarray': 'xarray 引擎',
      'rtab.fullpos': 'FullPos N320+SH',
      'rtab.batch': 'GribIndex 批解码',
      'rtab.fallback': '回退与自定义定义',
      'inst.title': '安装 gribx',
      'inst.desc': '标准 Wheel 仅依赖 numpy 和 xarray；仅当需解码超 24-bit J2K 或冷门模板时按需安装 eccodes 可选依赖。',
      'inst.cfgTitle': '自定义定义表与单源版本',
      'inst.cfgDesc': '无需重新编译内嵌 GXRG 注册表，即可在运行时叠加本地 ecCodes definitions 目录。',
      'inst.defs': '向 <code>xr.open_dataset</code> 或 <code>GribIndex.open</code> 传入 <code>definitions_path=["/path/to/defs"]</code> 与 <code>prefer_local=True</code>。',
      'inst.fb': '遇到 <code>PrecisionLimitError</code>（<code>bpv &gt; 24</code>）或实验性冷门模板时，可显式传参 <code>fallback="eccodes"</code>。',
      'inst.ver': '<code>Cargo.toml</code> 中的 <code>[workspace.package].version</code> 统一驱动 4 个 Crate、Wheel 与 <code>gribx.__version__</code>。',
      'bench.kicker': '04 / 实测性能基准',
      'bench.title': 'ERA5 L137 性能基准（465 MiB → 3.63 GiB）。',
      'bench.lead': '基于真实 ERA5 137 层全模式层数据，对比 gribx 与 cfgrib（冷/热 .idx）及 eccodes C 循环。',
      'bstat.s1Label': 'open_datasets 最高加速',
      'bstat.s1Sub': '2.609 s 对比 cfgrib 冷启动 99.847 s（8h, 3.63 GiB）',
      'bstat.s2Label': 'FullPos 解码加速',
      'bstat.s2Sub': '0.122 s 对比 cfgrib 4.116 s（原始 C 循环 22.3×）',
      'bstat.s3Label': '3.63 GiB 下额外 RSS 仅',
      'bstat.s3Sub': '7615.9 MiB RSS（目标 NumPy 数组本身占 7424.4 MiB）',
      'bstat.s4Label': '最大绝对误差',
      'bstat.s4Sub': '全部已测变量实现比特级 0.0 误差一致',
      'bench.note': '测试环境：26 核 Intel Xeon Gold 5320（Linux x86_64，RAYON_NUM_THREADS=26）· 数据：ERA5 L137 全模式层（1h = 549 msgs，4h = 2,196 msgs，8h = 4,392 msgs）。gribx 全程零 .idx 文件。',
      'btab.workload': 'ERA5 L137 工作负载',
      'btab.gribx': 'gribx（零 .idx）',
      'btab.cold': 'cfgrib（冷启动）',
      'btab.warm': 'cfgrib（热 .idx）',
      'btab.speedup': '加速比与峰值 RSS',
      'btab.parity': 'max_abs',
      'faq.kicker': '05 / 故障排查与 FAQ',
      'faq.title': '生产环境边界场景与文档托管。',
      'faq.lead': '损坏消息恢复、精度守卫、无索引兼容策略及 Read the Docs 静态部署。',
      'faq.listTitle': '常见问题解答',
      'faq.q1': '遇到截断或损坏的 GRIB 消息怎么办？',
      'faq.a1': '在 <code>xr.open_dataset</code> 中传入 <code>backend_kwargs={"errors": "ignore"}</code>，或在底层调用 <code>GribIndex.open(..., skip_corrupted=True)</code>；被跳过的字节偏移可通过 <code>idx.skipped_offsets</code> 检查。',
      'faq.q2': '为什么运行目录中没有生成 .idx 文件？',
      'faq.a2': '<code>gribx</code> 基于只读 <code>mmap</code> 在内存中直接完成段头索引；传入 <code>indexpath=""</code> 仅作为兼容 <code>cfgrib</code> 的无操作参数保留。',
      'faq.q3': '为什么 JPEG2000 解码抛出 PrecisionLimitError？',
      'faq.a3': '纯 Rust J2K 解码器（<code>hayro-jpeg2000</code>）采用 24 位浮点精度（Pitfall #6 守卫）。当 <code>bits_per_value &gt; 24</code> 时拒绝静默丢精度；请安装 <code>gribx[eccodes]</code> 并传入 <code>fallback="eccodes"</code>。',
      'faq.q4': 'Rust 与 Python 版本号如何保持同步？',
      'faq.a4': '<code>Cargo.toml</code> 的 <code>[workspace.package].version</code> 是唯一真源，自动驱动所有 Crate、<code>pyproject.toml</code>（<code>dynamic = ["version"]</code>）与 <code>gribx.__version__</code>。',
      'faq.deployTitle': '文档与静态托管',
      'faq.deployDesc': '本静态站点直接托管于 <code>docs/</code>，无需 Node.js 或 Sphinx 构建步骤。',
      'faq.rtd': '<code>.readthedocs.yaml</code> 直接将 <code>docs/.</code> 复制到 <code>$READTHEDOCS_OUTPUT/html/</code>，并校验 <code>index.html</code> 与 <code>assets/gribx-logo.svg</code>。',
      'faq.arch': '阅读 <code>ARCHITECTURE.md</code> 了解四 Crate 工作区（<code>gribx-defc</code>、<code>gribx-registry</code>、<code>gribx-core</code>、<code>gribx-py</code>）与 Python xarray 桥接层。',
      'faq.contrib': '阅读 <code>CONTRIBUTING.md</code> 了解零 SSD 损耗内存盘构建（<code>./tools/with_ramdisk.sh</code>），阅读 <code>SECURITY.md</code> 了解安全漏洞私密披露流程。',
      'footer.copy': 'gribx v0.1.0 · Apache-2.0 · 纯 Rust GRIB1/GRIB2 解码引擎',
      'footer.top': '顶部 ↑',
      'btn.copy': '复制',
      'btn.copied': '已复制'
    }
  };

  var MARQUEE_ITEMS = {
    en: [
      'Zero libeccodes Runtime',
      'ecCodes 2.50.0 GXRG Registry',
      'Zero .idx Sidecar Files',
      'MADV_RANDOM + MADV_DONTNEED',
      'Lock-Free Rayon SIMD Decoders',
      'Direct-to-NumPy Zero-Copy',
      'GRIB1 Second-Order (All 4 Variants)',
      'GRIB2 5.0 / 5.2 / 5.3 / 5.40 / 5.41 / 5.42 / 5.50 / 5.51',
      'ERA5 L137 max_abs = 0.0',
      'Opt-In fallback="eccodes"'
    ],
    zh: [
      '零 libeccodes 运行时依赖',
      'ecCodes 2.50.0 GXRG 编译态注册表',
      '零 .idx 磁盘索引文件',
      'MADV_RANDOM + 波前 MADV_DONTNEED',
      '无锁 Rayon SIMD 并行解码',
      '直写 NumPy 零拷贝输出',
      'GRIB1 全部四种二阶打包变体',
      'GRIB2 5.0 / 5.2 / 5.3 / 5.40 / 5.41 / 5.42 / 5.50 / 5.51',
      'ERA5 L137 max_abs = 0.0',
      '按需开启 fallback="eccodes"'
    ]
  };

  var STAGE_ORDER = ['xarray', 'fullpos', 'batch', 'fallback'];
  var STAGE_PRESETS = {
    xarray: {
      en: {
        cmd: 'import xarray as xr\n\nds = xr.open_dataset(\n    "era5_pl.grib",\n    engine="gribx",\n    backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}},\n)\ntemp = ds["t"].load()',
        out: '✓ mmap MADV_RANDOM indexed 549 msgs (0 .idx files written)\n✓ Dense zero-copy decode -> float32 (137, 721, 1440)',
        previewTitle: 'xarray.Dataset · engine="gribx"',
        previewHtml: '<div><span class="gx-tag">&lt;xarray.Dataset&gt;</span><br/>Dimensions: (isobaricInhPa: 37, latitude: 721, longitude: 1440)<br/>Data variables:<br/>&nbsp;&nbsp;t (isobaricInhPa, latitude, longitude) <span class="gx-teal">float32</span></div>',
        previewNote: 'max_abs vs cfgrib = 0.0 · zero libeccodes linked'
      },
      zh: {
        cmd: 'import xarray as xr\n\nds = xr.open_dataset(\n    "era5_pl.grib",\n    engine="gribx",\n    backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}},\n)\ntemp = ds["t"].load()',
        out: '✓ mmap MADV_RANDOM 已索引 549 条消息（0 个 .idx 文件）\n✓ 稠密零拷贝直写 -> float32 (137, 721, 1440)',
        previewTitle: 'xarray.Dataset · engine="gribx"',
        previewHtml: '<div><span class="gx-tag">&lt;xarray.Dataset&gt;</span><br/>Dimensions: (isobaricInhPa: 37, latitude: 721, longitude: 1440)<br/>Data variables:<br/>&nbsp;&nbsp;t (isobaricInhPa, latitude, longitude) <span class="gx-teal">float32</span></div>',
        previewNote: '与 cfgrib 对比 max_abs = 0.0 · 零 libeccodes 链接'
      }
    },
    fullpos: {
      en: {
        cmd: 'import gribx\n\n# Split mixed N320 reduced_gg + spherical harmonics (5.51)\ndatasets = gribx.open_datasets("fc_fullpos_l137.grib")',
        out: '✓ Single GribIndex reused across all paramId hypercubes\n✓ Decoded 4,392 msgs in 2.609 s (open 1.722 s, decode 0.887 s)',
        previewTitle: 'gribx.open_datasets · FullPos L137',
        previewHtml: '<div>[0] <span class="gx-tag">reduced_gg (N320)</span> q, clwc, ciwc, cc (137 levels)<br/>[1] <span class="gx-teal">sh (5.51 complex)</span> vo, d, t, lnsp (spectral)</div>',
        previewNote: '38.3× faster than cfgrib cold (99.847 s) · max_abs = 0.0'
      },
      zh: {
        cmd: 'import gribx\n\n# 自动拆分 N320 约化高斯网格与球谐谱 (5.51)\ndatasets = gribx.open_datasets("fc_fullpos_l137.grib")',
        out: '✓ 单次 GribIndex 跨全部 paramId 超立方复用\n✓ 4,392 条消息耗时 2.609 s（索引 1.722 s，解码 0.887 s）',
        previewTitle: 'gribx.open_datasets · FullPos L137',
        previewHtml: '<div>[0] <span class="gx-tag">reduced_gg (N320)</span> q, clwc, ciwc, cc（137 层）<br/>[1] <span class="gx-teal">sh (5.51 复打包)</span> vo, d, t, lnsp（球谐谱）</div>',
        previewNote: '较 cfgrib 冷启动（99.847 s）快 38.3 倍 · max_abs = 0.0'
      }
    },
    batch: {
      en: {
        cmd: 'import gribx\n\nidx = gribx.GribIndex.open("era5_1h.grib")\nindices = [i for i, m in enumerate(idx.metadata()) if m["shortName"] == "t"]\narr = idx.decode_batch(indices, dtype="float32")',
        out: '✓ Rayon lock-free batch decoded 137 fields in 0.090 s\n✓ 48 MiB wavefronts released consumed pages via MADV_DONTNEED',
        previewTitle: 'GribIndex.decode_batch · Raw SIMD',
        previewHtml: '<div><span class="gx-tag">ndarray</span> shape=(137, 542080) dtype=float32<br/>Rust py.detach() -> direct mutable buffer write</div>',
        previewNote: '22.3× faster than eccodes C decode loop (2.012 s)'
      },
      zh: {
        cmd: 'import gribx\n\nidx = gribx.GribIndex.open("era5_1h.grib")\nindices = [i for i, m in enumerate(idx.metadata()) if m["shortName"] == "t"]\narr = idx.decode_batch(indices, dtype="float32")',
        out: '✓ Rayon 无锁批量解码 137 层仅耗时 0.090 s\n✓ 48 MiB 波前解码后通过 MADV_DONTNEED 释放只读映射页',
        previewTitle: 'GribIndex.decode_batch · 原始 SIMD',
        previewHtml: '<div><span class="gx-tag">ndarray</span> shape=(137, 542080) dtype=float32<br/>Rust py.detach() -> 直写预分配 NumPy 缓冲区</div>',
        previewNote: '较 eccodes C 解码循环（2.012 s）快 22.3 倍'
      }
    },
    fallback: {
      en: {
        cmd: 'import xarray as xr\n\nds = xr.open_dataset(\n    "exotic_or_truncated.grib2",\n    engine="gribx",\n    backend_kwargs={"errors": "ignore", "fallback": "eccodes"},\n)',
        out: '✓ Skipped truncated frame via skip_corrupted=True\n✓ Routed bpv=28 JPEG2000 field safely to eccodes fallback',
        previewTitle: 'PrecisionLimitError Guard & Recovery',
        previewHtml: '<div><span class="gx-tag">errors="ignore"</span> skips corrupted GRIB frames<br/><span class="gx-teal">fallback="eccodes"</span> handles bpv &gt; 24 J2K on demand</div>',
        previewNote: 'Requires pip install "gribx[eccodes]" only when fallback="eccodes"'
      },
      zh: {
        cmd: 'import xarray as xr\n\nds = xr.open_dataset(\n    "exotic_or_truncated.grib2",\n    engine="gribx",\n    backend_kwargs={"errors": "ignore", "fallback": "eccodes"},\n)',
        out: '✓ 已通过 skip_corrupted=True 跳过截断损坏帧\n✓ 已将 bpv=28 的 JPEG2000 场安全路由至 eccodes 回退解码',
        previewTitle: '精度守卫与容错恢复',
        previewHtml: '<div><span class="gx-tag">errors="ignore"</span> 安全跳过损坏 GRIB 帧<br/><span class="gx-teal">fallback="eccodes"</span> 按需接管 bpv &gt; 24 J2K 字段</div>',
        previewNote: '仅当显式开启 fallback="eccodes" 时需要安装 gribx[eccodes]'
      }
    }
  };

  var REF_TABS = {
    xarray: {
      en: {
        title: 'Drop-In xarray Engine (Zero .idx)',
        desc: 'Open single-grid or filtered GRIB1/GRIB2 files directly through xarray without creating sidecar .idx files or acquiring ECCODES_LOCK.',
        bullets: [
          'Registers the <code>gribx</code> xarray backend entrypoint automatically on install.',
          'Supports <code>filter_by_keys</code>, <code>time_dims</code>, <code>encode_cf</code>, <code>squeeze</code>, and <code>errors</code>.',
          'Dense hypercubes use a single-allocation zero-copy <code>GribxOnDiskArray</code> fast path.'
        ],
        label: 'python · xr.open_dataset',
        code: 'import xarray as xr\n\n' +
              'ds = xr.open_dataset(\n' +
              '    "era5_levels.grib",\n' +
              '    engine="gribx",\n' +
              '    backend_kwargs={\n' +
              '        "filter_by_keys": {"shortName": ["t", "q"]},\n' +
              '        "errors": "warn",\n' +
              '    },\n' +
              ')\n' +
              'print(ds.data_vars)'
      },
      zh: {
        title: '无缝兼容 xarray 引擎（零 .idx 文件）',
        desc: '直接通过 xarray 打开单一网格或过滤后的 GRIB1/GRIB2 文件，不生成任何 .idx 磁盘文件，也无 ECCODES_LOCK 锁竞争。',
        bullets: [
          '安装后自动注册 <code>gribx</code> xarray 后端入口。',
          '完整兼容 <code>filter_by_keys</code>、<code>time_dims</code>、<code>encode_cf</code>、<code>squeeze</code> 与 <code>errors</code>。',
          '稠密超立方自动走单次分配零拷贝 <code>GribxOnDiskArray</code> 快速路径。'
        ],
        label: 'python · xr.open_dataset',
        code: 'import xarray as xr\n\n' +
              'ds = xr.open_dataset(\n' +
              '    "era5_levels.grib",\n' +
              '    engine="gribx",\n' +
              '    backend_kwargs={\n' +
              '        "filter_by_keys": {"shortName": ["t", "q"]},\n' +
              '        "errors": "warn",\n' +
              '    },\n' +
              ')\n' +
              'print(ds.data_vars)'
      }
    },
    fullpos: {
      en: {
        title: 'Multi-Grid FullPos (Spectral + Reduced Gaussian N320)',
        desc: 'Split heterogeneous forecast files containing spherical harmonics (5.51) and N320 reduced Gaussian grids into clean hypercubes with a single mmap pass.',
        bullets: [
          '<code>gribx.open_datasets</code> reuses a single <code>GribIndex</code> across all <code>paramId</code> groups.',
          'Handles ECMWF spectral complex (<code>5.51</code>) and reduced Gaussian <code>pl</code> expansion natively.',
          'Selective filtering (e.g. <code>t + q</code>) cuts 8h 3.63 GiB open+decode down to 1.063 s (28.1× faster than cfgrib).'
        ],
        label: 'python · gribx.open_datasets',
        code: 'import gribx\n\n' +
              '# Open mixed spectral + N320 reduced_gg FullPos output\n' +
              'datasets = gribx.open_datasets("fc_fullpos_l137.grib")\n' +
              'for i, ds in enumerate(datasets):\n' +
              '    print(i, list(ds.data_vars), ds.dims)\n\n' +
              '# Or select specific variables across 137 model levels\n' +
              'tq_sets = gribx.open_datasets(\n' +
              '    "era5_8h_3.63GiB.grib",\n' +
              '    backend_kwargs={"filter_by_keys": {"shortName": ["t", "q"]}},\n' +
              ')'
      },
      zh: {
        title: 'FullPos 多网格工作流（球谐谱 + N320 约化高斯网格）',
        desc: '在单次 mmap 扫描中自动将混含球谐谱（5.51）与 N320 约化高斯网格的预报输出拆分为兼容的 xarray 数据集列表。',
        bullets: [
          '<code>gribx.open_datasets</code> 在所有 <code>paramId</code> 间复用同一次 <code>GribIndex</code> 扫描结果。',
          '原生解码 ECMWF 谱复打包（<code>5.51</code>）与约化高斯网格 <code>pl</code> 坐标展开。',
          '选择性变量过滤（如 <code>t + q</code>）可在 8h 3.63 GiB 数据上实现 1.063 s 极速加载（较 cfgrib 快 28.1 倍）。'
        ],
        label: 'python · gribx.open_datasets',
        code: 'import gribx\n\n' +
              '# 自动拆分球谐谱 + N320 reduced_gg 混合 FullPos 文件\n' +
              'datasets = gribx.open_datasets("fc_fullpos_l137.grib")\n' +
              'for i, ds in enumerate(datasets):\n' +
              '    print(i, list(ds.data_vars), ds.dims)\n\n' +
              '# 或针对 137 层文件仅选择特定变量\n' +
              'tq_sets = gribx.open_datasets(\n' +
              '    "era5_8h_3.63GiB.grib",\n' +
              '    backend_kwargs={"filter_by_keys": {"shortName": ["t", "q"]}},\n' +
              ')'
      }
    },
    batch: {
      en: {
        title: 'Low-Level GribIndex & Rayon decode_batch',
        desc: 'Bypass xarray metadata overhead when training ML models or streaming raw 2D slabs directly into contiguous NumPy arrays.',
        bullets: [
          '<code>GribIndex.open</code> maps the file read-only with <code>MADV_RANDOM</code>.',
          '<code>decode_batch(indices, dtype="float32"|"float64")</code> releases the GIL via <code>py.detach</code>.',
          'Processes large batches in 48 MiB wavefronts and invokes interior <code>MADV_DONTNEED</code>.'
        ],
        label: 'python · gribx.GribIndex',
        code: 'import gribx\n\n' +
              'idx = gribx.GribIndex.open("era5_1h.grib", read_pv=True)\n' +
              'metas = idx.metadata()\n' +
              't_indices = [\n' +
              '    i for i, m in enumerate(metas)\n' +
              '    if m["shortName"] == "t" and m["typeOfLevel"] == "hybrid"\n' +
              ']\n' +
              'slab = idx.decode_batch(t_indices, dtype="float32")\n' +
              'coords = idx.grid_coordinates(t_indices[0])'
      },
      zh: {
        title: '底层 GribIndex 与 Rayon 零拷贝批解码',
        desc: '在科学机器学习或高吞吐数组流水线中绕过 xarray 元数据封装，直接以 Rust 多线程波前写入连续 NumPy 数组。',
        bullets: [
          '<code>GribIndex.open</code> 使用 <code>MADV_RANDOM</code> 只读映射大文件。',
          '<code>decode_batch(indices, dtype="float32"|"float64")</code> 通过 <code>py.detach</code> 完全释放 GIL。',
          '大批量解码以 48 MiB 波前推进，并通过页对齐内区间 <code>MADV_DONTNEED</code> 抑制 RSS 膨胀。'
        ],
        label: 'python · gribx.GribIndex',
        code: 'import gribx\n\n' +
              'idx = gribx.GribIndex.open("era5_1h.grib", read_pv=True)\n' +
              'metas = idx.metadata()\n' +
              't_indices = [\n' +
              '    i for i, m in enumerate(metas)\n' +
              '    if m["shortName"] == "t" and m["typeOfLevel"] == "hybrid"\n' +
              ']\n' +
              'slab = idx.decode_batch(t_indices, dtype="float32")\n' +
              'coords = idx.grid_coordinates(t_indices[0])'
      }
    },
    fallback: {
      en: {
        title: 'Custom definitions_path, Recovery & Opt-In Fallback',
        desc: 'Stay pure-Rust by default while retaining safe escape hatches for custom WMO centers, corrupted streams, and >24-bit JPEG2000.',
        bullets: [
          'Overlay local ecCodes definition directories with <code>definitions_path</code> + <code>prefer_local=True</code>.',
          'Recover valid messages around truncated records via <code>errors="ignore"</code> or <code>skip_corrupted=True</code>.',
          'Opt into <code>fallback="eccodes"</code> (requires <code>gribx[eccodes]</code>) for <code>bpv &gt; 24</code> J2K.'
        ],
        label: 'python · overlays & fallback',
        code: 'import gribx\nimport xarray as xr\n\n' +
              '# 1. Corrupted-message recovery at the Rust scanner level\n' +
              'idx = gribx.GribIndex.open("stream.grib2", skip_corrupted=True)\n' +
              'print("Skipped byte offsets:", idx.skipped_offsets)\n\n' +
              '# 2. Custom definitions overlay + opt-in eccodes fallback\n' +
              'ds = xr.open_dataset(\n' +
              '    "custom_center.grib2",\n' +
              '    engine="gribx",\n' +
              '    backend_kwargs={\n' +
              '        "definitions_path": ["./local_defs"],\n' +
              '        "prefer_local": True,\n' +
              '        "fallback": "eccodes",\n' +
              '    },\n' +
              ')'
      },
      zh: {
        title: '自定义定义表叠加、损坏恢复与按需 ecCodes 回退',
        desc: '默认保持纯 Rust 零 C 依赖运行，同时为机构私有定义表、截断数据流与 >24-bit JPEG2000 保留清晰逃生通道。',
        bullets: [
          '通过 <code>definitions_path</code> 与 <code>prefer_local=True</code> 叠加本地 ecCodes 定义树。',
          '通过 <code>errors="ignore"</code> 或 <code>skip_corrupted=True</code> 跳过截断帧并继续解析有效数据。',
          '为 <code>bpv &gt; 24</code> J2K 或冷门模板按需开启 <code>fallback="eccodes"</code>（需 <code>gribx[eccodes]</code>）。'
        ],
        label: 'python · 叠加定义与回退',
        code: 'import gribx\nimport xarray as xr\n\n' +
              '# 1. Rust 扫描层跳过截断/损坏消息\n' +
              'idx = gribx.GribIndex.open("stream.grib2", skip_corrupted=True)\n' +
              'print("跳过的字节偏移:", idx.skipped_offsets)\n\n' +
              '# 2. 叠加本地定义目录并按需启用 eccodes 回退\n' +
              'ds = xr.open_dataset(\n' +
              '    "custom_center.grib2",\n' +
              '    engine="gribx",\n' +
              '    backend_kwargs={\n' +
              '        "definitions_path": ["./local_defs"],\n' +
              '        "prefer_local": True,\n' +
              '        "fallback": "eccodes",\n' +
              '    },\n' +
              ')'
      }
    }
  };

  var currentLang = 'en';
  var currentTab = 'xarray';
  var currentStageIdx = 0;
  var stagePaused = false;
  var stageTimer = null;

  var CHECK_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3.5 8.5 6.5 11.5 12.5 4.5"/></svg>';

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightCode(raw) {
    return raw.split('\n').map(function (line) {
      var trimmed = line.trim();
      if (trimmed.indexOf('#') === 0) {
        return '<span class="tok-cmt">' + escapeHtml(line) + '</span>';
      }
      var esc = escapeHtml(line);
      esc = esc.replace(/\b(import|from|for|in|if|and|print)\b/g, '<span class="tok-cmd">$1</span>');
      esc = esc.replace(/^(\$\s*)?(pip|maturin|cargo|\.\/tools\/with_ramdisk\.sh)\b/, function (_, dollar, cmd) {
        return (dollar || '') + '<span class="tok-cmd">' + cmd + '</span>';
      });
      esc = esc.replace(/(&quot;[^&]*&quot;|"[^"]*")/g, '<span class="tok-str">$1</span>');
      esc = esc.replace(/(\s)(--[a-zA-Z0-9-]+)/g, '$1<span class="tok-flag">$2</span>');
      return esc;
    }).join('\n');
  }

  function getSavedLang() {
    try {
      var saved = localStorage.getItem('gribx-lang');
      if (saved === 'en' || saved === 'zh') return saved;
    } catch (e) {}
    return 'en';
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('gribx-theme', theme);
    } catch (e) {}

    var wordmark = document.getElementById('hero-wordmark');
    if (wordmark) {
      wordmark.src = theme === 'dark'
        ? 'assets/gribx-wordmark-dark.svg'
        : 'assets/gribx-wordmark.svg';
    }

    var whyPlate = document.getElementById('why-plate');
    if (whyPlate) {
      whyPlate.src = theme === 'dark'
        ? 'assets/why-gribx-dark.svg'
        : 'assets/why-gribx.svg';
    }

    var benchPlate = document.getElementById('bench-plate');
    if (benchPlate) {
      benchPlate.src = theme === 'dark'
        ? 'assets/benchmarks-era5-dark.svg'
        : 'assets/benchmarks-era5.svg';
    }

    var label = document.getElementById('theme-label');
    if (label) {
      var nextKey = theme === 'dark' ? 'theme.light' : 'theme.dark';
      label.setAttribute('data-i18n', nextKey);
      label.textContent = I18N[currentLang][nextKey];
    }

    var icon = document.getElementById('theme-icon');
    if (icon) {
      icon.textContent = theme === 'dark' ? '☀' : '◐';
    }
  }

  /* ---------- Hero Auto-Cycling Split Stage ---------- */
  function renderStage(idx, restartProgress) {
    currentStageIdx = idx;
    var key = STAGE_ORDER[idx];
    var data = STAGE_PRESETS[key][currentLang];
    var split = document.getElementById('stage-split');
    if (!split) return;

    split.innerHTML =
      '<div class="stage-pane stage-pane--term stage-animate">' +
        '<div class="stage-pane-label"><span>PYTHON / RUST CORE</span><span>gribx v0.1.0</span></div>' +
        '<pre class="stage-cmd"><code>' + highlightCode(data.cmd) + '</code></pre>' +
        '<pre class="stage-out"><code>' + escapeHtml(data.out) + '</code></pre>' +
      '</div>' +
      '<div class="stage-pane stage-animate">' +
        '<div class="stage-pane-label"><span>OUTPUT STATE</span><span>' + escapeHtml(data.previewTitle) + '</span></div>' +
        '<div class="stage-sheet">' +
          data.previewHtml +
          '<div class="gx-note">' + escapeHtml(data.previewNote) + '</div>' +
        '</div>' +
      '</div>';

    var buttons = document.querySelectorAll('.stage-preset-btn');
    for (var i = 0; i < buttons.length; i++) {
      var active = buttons[i].getAttribute('data-stage') === key;
      buttons[i].classList.toggle('is-active', active);
      buttons[i].setAttribute('aria-selected', active ? 'true' : 'false');
    }

    if (restartProgress) {
      resetProgressBar();
    }
  }

  function resetProgressBar() {
    var bar = document.getElementById('stage-progress');
    if (!bar) return;
    bar.classList.remove('is-running', 'is-paused');
    void bar.offsetWidth;
    if (!stagePaused) {
      bar.classList.add('is-running');
    }
  }

  function startStageCycle() {
    stopStageCycle();
    var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || stagePaused) return;
    stageTimer = setInterval(function () {
      if (!stagePaused) {
        renderStage((currentStageIdx + 1) % STAGE_ORDER.length, true);
      }
    }, 6500);
  }

  function stopStageCycle() {
    if (stageTimer) {
      clearInterval(stageTimer);
      stageTimer = null;
    }
  }

  function setStagePaused(paused) {
    stagePaused = paused;
    var bar = document.getElementById('stage-progress');
    var status = document.getElementById('stage-status');
    if (bar) {
      bar.classList.toggle('is-paused', paused);
    }
    if (status) {
      status.textContent = I18N[currentLang][paused ? 'stage.paused' : 'stage.auto'];
    }
    if (paused) {
      stopStageCycle();
    } else {
      resetProgressBar();
      startStageCycle();
    }
  }

  /* ---------- Infinite Marquee Strip ---------- */
  function renderMarquee() {
    var track = document.getElementById('marquee-track');
    if (!track) return;
    var items = MARQUEE_ITEMS[currentLang];
    var groupHtml = items.map(function (item) {
      return '<span>' + escapeHtml(item) + '</span><span class="marquee-sep" aria-hidden="true">·</span>';
    }).join('');
    track.innerHTML =
      '<div class="marquee-group">' + groupHtml + '</div>' +
      '<div class="marquee-group" aria-hidden="true">' + groupHtml + '</div>';
  }

  /* ---------- Underline Reference Tabs ---------- */
  function updateTabIndicator() {
    var activeBtn = document.querySelector('.u-tab[aria-selected="true"]');
    var indicator = document.getElementById('u-tab-indicator');
    var container = document.getElementById('underline-tabs');
    if (!activeBtn || !indicator || !container) return;
    indicator.style.width = activeBtn.offsetWidth + 'px';
    indicator.style.transform = 'translateX(' + activeBtn.offsetLeft + 'px)';
  }

  function renderRefTab(tabId) {
    var panel = document.getElementById('ref-panel');
    if (!panel || !REF_TABS[tabId]) return;
    currentTab = tabId;

    var data = REF_TABS[tabId][currentLang];
    var copyText = I18N[currentLang]['btn.copy'];
    var bulletsHtml = data.bullets.map(function (b) {
      return '<li>' + b + '</li>';
    }).join('');

    panel.innerHTML =
      '<div class="ref-info">' +
        '<h3>' + escapeHtml(data.title) + '</h3>' +
        '<p>' + escapeHtml(data.desc) + '</p>' +
        '<ul class="ref-list">' + bulletsHtml + '</ul>' +
      '</div>' +
      '<div class="code-card">' +
        '<div class="code-head">' +
          '<span>' + escapeHtml(data.label) + '</span>' +
          '<button type="button" class="copy-btn" data-copy-target="ref-code-pre">' + escapeHtml(copyText) + '</button>' +
        '</div>' +
        '<pre id="ref-code-pre" class="code-body"><code>' + highlightCode(data.code) + '</code></pre>' +
      '</div>';

    var buttons = document.querySelectorAll('.u-tab');
    for (var i = 0; i < buttons.length; i++) {
      var selected = buttons[i].getAttribute('data-tab') === tabId;
      buttons[i].setAttribute('aria-selected', selected ? 'true' : 'false');
    }

    updateTabIndicator();
    bindCopyButtons(panel);
  }

  /* ---------- Bilingual Switcher ---------- */
  var HTML_KEYS = {
    'hero.title': true,
    'inst.defs': true,
    'inst.fb': true,
    'inst.ver': true,
    'faq.a1': true,
    'faq.a2': true,
    'faq.a3': true,
    'faq.a4': true,
    'faq.deployDesc': true,
    'faq.rtd': true,
    'faq.arch': true,
    'faq.contrib': true
  };

  function applyLang(lang) {
    if (lang !== 'en' && lang !== 'zh') return;
    currentLang = lang;
    try {
      localStorage.setItem('gribx-lang', lang);
    } catch (e) {}

    document.documentElement.setAttribute('lang', lang === 'zh' ? 'zh-CN' : 'en');

    var btnEn = document.getElementById('lang-en');
    var btnZh = document.getElementById('lang-zh');
    if (btnEn && btnZh) {
      btnEn.classList.toggle('is-active', lang === 'en');
      btnZh.classList.toggle('is-active', lang === 'zh');
    }

    var nodes = document.querySelectorAll('[data-i18n]');
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      var key = el.getAttribute('data-i18n');
      if (I18N[lang][key] !== undefined) {
        if (HTML_KEYS[key]) {
          el.innerHTML = I18N[lang][key];
        } else {
          el.textContent = I18N[lang][key];
        }
      }
    }

    var status = document.getElementById('stage-status');
    if (status) {
      status.textContent = I18N[lang][stagePaused ? 'stage.paused' : 'stage.auto'];
    }

    renderMarquee();
    renderStage(currentStageIdx, false);
    renderRefTab(currentTab);
  }

  /* ---------- Copy-to-Clipboard ---------- */
  function copyTextToClipboard(text, button) {
    function markCopied() {
      var original = I18N[currentLang]['btn.copy'];
      button.innerHTML = CHECK_SVG + '<span>' + escapeHtml(I18N[currentLang]['btn.copied']) + '</span>';
      button.classList.add('is-copied');
      setTimeout(function () {
        button.textContent = original;
        button.classList.remove('is-copied');
      }, 1500);
    }

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(markCopied).catch(function () {
        fallbackCopy(text, markCopied);
      });
    } else {
      fallbackCopy(text, markCopied);
    }
  }

  function fallbackCopy(text, onSuccess) {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand('copy');
      onSuccess();
    } catch (e) {}
    document.body.removeChild(ta);
  }

  function bindCopyButtons(root) {
    var scope = root || document;
    var btns = scope.querySelectorAll('.copy-btn[data-copy-target]');
    for (var i = 0; i < btns.length; i++) {
      (function (btn) {
        if (btn.getAttribute('data-bound') === '1') return;
        btn.setAttribute('data-bound', '1');
        btn.addEventListener('click', function () {
          var targetId = btn.getAttribute('data-copy-target');
          var targetEl = document.getElementById(targetId);
          if (targetEl) {
            copyTextToClipboard(targetEl.textContent || '', btn);
          }
        });
      })(btns[i]);
    }
  }

  /* ---------- Scroll Reveal Observer ---------- */
  function initScrollReveals() {
    var els = document.querySelectorAll('.reveal');
    if (!('IntersectionObserver' in window)) {
      for (var i = 0; i < els.length; i++) {
        els[i].classList.add('is-visible');
      }
      return;
    }

    var observer = new IntersectionObserver(function (entries) {
      for (var j = 0; j < entries.length; j++) {
        if (entries[j].isIntersecting) {
          entries[j].target.classList.add('is-visible');
          observer.unobserve(entries[j].target);
        }
      }
    }, { threshold: 0.08 });

    for (var k = 0; k < els.length; k++) {
      observer.observe(els[k]);
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    currentLang = getSavedLang();

    var initialTheme = document.documentElement.getAttribute('data-theme') || 'light';
    applyTheme(initialTheme);

    var themeToggle = document.getElementById('theme-toggle');
    if (themeToggle) {
      themeToggle.addEventListener('click', function () {
        var active = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
        applyTheme(active === 'dark' ? 'light' : 'dark');
      });
    }

    var btnEn = document.getElementById('lang-en');
    var btnZh = document.getElementById('lang-zh');
    if (btnEn) btnEn.addEventListener('click', function () { applyLang('en'); });
    if (btnZh) btnZh.addEventListener('click', function () { applyLang('zh'); });

    var stageCard = document.getElementById('hero-stage');
    if (stageCard) {
      stageCard.addEventListener('mouseenter', function () { setStagePaused(true); });
      stageCard.addEventListener('mouseleave', function () { setStagePaused(false); });
    }

    var stageBtns = document.querySelectorAll('.stage-preset-btn[data-stage]');
    for (var i = 0; i < stageBtns.length; i++) {
      (function (btn, idx) {
        btn.addEventListener('click', function () {
          setStagePaused(true);
          renderStage(idx, false);
        });
      })(stageBtns[i], i);
    }

    var tabButtons = document.querySelectorAll('.u-tab[data-tab]');
    for (var j = 0; j < tabButtons.length; j++) {
      (function (btn, idx) {
        btn.addEventListener('click', function () {
          renderRefTab(btn.getAttribute('data-tab'));
        });
        btn.addEventListener('keydown', function (ev) {
          if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
            ev.preventDefault();
            var dir = ev.key === 'ArrowRight' ? 1 : -1;
            var nextIdx = (idx + dir + tabButtons.length) % tabButtons.length;
            var nextBtn = tabButtons[nextIdx];
            nextBtn.focus();
            renderRefTab(nextBtn.getAttribute('data-tab'));
          }
        });
      })(tabButtons[j], j);
    }

    window.addEventListener('resize', updateTabIndicator);

    applyLang(currentLang);
    bindCopyButtons(document);
    initScrollReveals();
    startStageCycle();
  });
})();
