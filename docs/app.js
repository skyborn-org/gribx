/* ==========================================================================
   gribx Docs — Theme Switcher, Bilingual EN/中文, Code Tabs &
   Interactive Right-Hand Vertical Scroll Ruler
   Apache-2.0
   ========================================================================== */

(function () {
  'use strict';

  var SECTIONS = [];

  function collectSections() {
    SECTIONS = [];
    var els = document.querySelectorAll('main section[id][data-anchor-label]');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      SECTIONS.push({
        id: el.id,
        en: el.getAttribute('data-anchor-label') || el.id.toUpperCase(),
        zh: el.getAttribute('data-anchor-label-zh') || el.getAttribute('data-anchor-label') || el.id.toUpperCase()
      });
    }
  }

  var I18N = {
    en: {
      'skip.main': 'Skip to main content',
      'nav.gribx': 'GRIBX',
      'nav.highlights': 'HIGHLIGHTS',
      'nav.benchmarks': 'BENCHMARKS',
      'nav.code': 'CODE',
      'nav.formats': 'FORMATS',
      'nav.getit': 'GET IT',
      'nav.docs': 'DOCS',
      'nav.atlas': 'ATLAS',
      'nav.more': 'MORE',
      'eye.gribx': '01 / GRIBX',
      'eye.gribxMeta': 'PURE RUST · GRIB1 & GRIB2 · V0.9.1',
      'hero.title': 'Weather data, <span class="accent">decoded &amp; written</span> in pure Rust.',
      'hero.sub': 'Read GRIB1, GRIB2, and .zip/.tar/.gz/.zst archives directly into NumPy, xarray (+ open_datatree &amp; CF-1.8 CRS), Arrow, DLPack v1.0, and Zarr v3 / Icechunk, stream datasets back with GribWriter, wave spectra, and quantize_bits, and route I/O safely with dynamic StorageMedium &amp; OS/cgroup/HPC planning—with zero C library installs and zero .idx files.',
      'hero.ctaInstall': 'PIP INSTALL GRIBX',
      'hero.ctaAtlas': 'ARCHITECTURE ATLAS ↗',
      'hero.ctaDocs': 'DOCUMENTATION →',
      'hero.ctaGithub': 'VIEW ON GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · MACOS · LINUX · WINDOWS',
      'hero.reelLabel': 'LAUNCH REEL · 1080P60',
      'hero.reelMeta': '26.25 S · SOUND ON VIA CONTROLS',
      'hero.reelCap': 'Zero C libraries (embedded ecCodes 2.51.0), dynamic StorageMedium &amp; OS/cgroup/HPC planner, streaming GribWriter (DataTree, wave spectra, quantize_bits &amp; EncodePool), SQLite GribCatalog + STAC v1.0, Zarr v3 Grib1Codec/Grib2Codec &amp; Icechunk, DLPack v1.0 (f32/f64/f16/bf16) &amp; Arrow C Stream, CF-1.8 CRS injection, and 38.3× faster decoding.',
      'eye.highlights': '02 / HIGHLIGHTS',
      'eye.highlightsMeta': 'ZERO C LIBS · ZERO .IDX',
      'hl.title': 'Fast by <span class="accent">design.</span>',
      'hl.lead': 'Built to replace C library setup and sidecar index locks with self-contained Rust wheels.',
      'hl.c1Title': 'Zero C Dependencies',
      'hl.c1Desc': 'Ships an embedded ecCodes 2.51.0 WMO &amp; MARS registry (MT 37/38, PDT 4.208–4.212, GDT 3.140 flags) inside a self-contained (&lt;=3.5 MiB) wheel requiring only numpy and xarray.',
      'hl.c2Title': 'Zero .idx Sidecars &amp; Storage Routing',
      'hl.c2Desc': 'Scans GRIB1/GRIB2 headers and .zip/.tar/.gz/.zst containers in memory with dynamic StorageMedium SSD/HDD/Network-or-Tape routing, lock-free Rayon decoding, and Linux MADV_WILLNEED cold-read prefetch.',
      'hl.c3Title': 'Bit-Exact Parity',
      'hl.c3Desc': 'Verified max_abs = 0.0 across 5.53 Bi-Fourier, 5.1, 5.40000/5.40010, 5.50000–5.50002, &le;64-bit Simple/Complex, 5.40 JPEG2000, radar 3.120, icosahedral 3.100, and GRIB1 grid_ieee/second-order + ldn 17/23 parity.',
      'hl.c4Title': 'Planner, Catalog &amp; Lakehouse',
      'hl.c4Desc': 'Probes OS/cgroup/HPC &amp; StorageMedium limits (probe_system_memory, probe_storage_medium), plans u128 budgets (resource_budget + FullPos, chunks=&quot;plan&quot;, HostLease), exports Zarr v3 Grib1Codec/Grib2Codec, zero-I/O ManifestStore, Icechunk commits &amp; STAC v1.0 GribCatalog, and reads cloud ZIPs via SigV4/obstore/fsspec.',
      'hl.c5Title': 'Streaming GribWriter &amp; GRIB1/2',
      'hl.c5Desc': 'Stream atomic/append writes with GribWriter (Dataset/DataTree) &amp; parallel EncodePool, template-free GridSpec builders, multi-message template cloning, mantissa quantize_bits, wave spectra PDTs 4.99–4.104 &amp; Section 3.1000–3.1200 across GRIB1 and GRIB2.',
      'hl.c6Title': 'DataTree, DLPack, Polytope &amp; CLI',
      'hl.c6Desc': 'open_datatree, values_dtype=&quot;auto&quot;, disambiguate_unknown, unstructured clat/clon coords, CF-1.8 CRS + WKT2, zero-copy DLPack v1.0 (f32/f64/f16/bf16) &amp; Arrow C Stream, GribJump (incl. 2nd-order &amp; J2K), check_grib/MARS, TTY guards, and 18 CLI subcommands (incl. from-netcdf, doctor &amp; probe-remote).',
      'eye.benchmarks': '03 / BENCHMARKS',
      'eye.benchmarksMeta': 'BIT-EXACT · MAX_ABS = 0.0 · 26 THREADS',
      'bench.title': '38× faster. <span class="accent">Lower RSS.</span>',
      'bench.lead': 'Multi-grid GRIB archives (465 MiB to 3.63 GiB) on 26-core Intel Xeon Gold 5320 (Linux x86_64) with zero .idx files.',
      'btab.workload': 'Workload',
      'btab.gribx': 'gribx',
      'btab.cold': 'cfgrib cold',
      'btab.warm': 'cfgrib warm',
      'btab.rss': 'Peak RSS',
      'btab.speedup': 'Speedup',
      'eye.code': '04 / CODE',
      'eye.codeMeta': 'READ · MULTI-GRID · WRITE',
      'code.title': 'Read &amp; write <span class="accent">in Python.</span>',
      'code.lead': 'Drop-in xarray reading, multi-grid hypercube splitting, and native GRIB2 encoding.',
      'tab.read': 'xarray Read',
      'tab.multigrid': 'Multi-Grid',
      'tab.write': 'Write GRIB2',
      'tab.batch': 'Planner, Batch &amp; CLI',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED',
      'btn.copyFailed': 'COPY FAILED',
      'status.copied': 'Copied to clipboard',
      'status.copyFailed': 'Copy failed',
      'aria.brandHome': 'gribx home',
      'aria.primaryNav': 'Primary navigation',
      'aria.contrastToggle': 'Toggle high contrast mode',
      'aria.themeToggle': 'Toggle color theme',
      'aria.langSwitch': 'Language switcher',
      'aria.mobileNav': 'Toggle navigation menu',
      'aria.moreNav': 'More navigation links',
      'aria.promoVideo': 'gribx launch reel video',
      'aria.benchTable': 'Benchmark comparison table',
      'aria.codeTabs': 'Code examples',
      'aria.sectionShortcuts': 'Section shortcuts',
      'aria.scrollRuler': 'Page scroll ruler',
      'aria.ecosystemNav': 'Skyborn ecosystem',
      'eye.formats': '05 / FORMATS',
      'eye.formatsMeta': 'GRIB1 & GRIB2 · WMO TABLES',
      'fmt.title': 'Templates &amp; <span class="accent">projections.</span>',
      'fmt.lead': 'Pure-Rust codecs for standard WMO grids, spectral harmonics, and compressed data sections.',
      'fmt.packHead': 'PACKING TEMPLATES',
      'fmt.gridHead': 'GRID PROJECTIONS',
      'guide.quickstart': 'Install prebuilt wheels, open multi-grid GRIB datasets in xarray, decode batches, and write GRIB2.',
      'guide.arch': '4-crate pure-Rust workspace layering, embedded ecCodes registry, GribJump, and zero-C codecs.',
      'guide.planner': 'Dynamic resource_budget() limits, streaming GribWriter, SQLite GribCatalog, and virtual references.',
      'atlas.eyebrow': 'INTERACTIVE ARCHITECTURE &amp; FEATURE ATLAS',
      'atlas.title': 'Explore all 4 Rust crates, WMO templates, GribJump, GribWriter &amp; 18 CLI commands',
      'atlas.desc': 'Inspect crate dependencies, GRIB1/GRIB2 codecs, GribCatalog, resource planner budgets, and Polytope/Arrow bridges on a zoomable blueprint canvas.',
      'atlas.btn': 'OPEN ARCHITECTURE ATLAS ↗',
      'eye.getit': '06 / GET GRIBX',
      'eye.getitMeta': 'PYPI · DOCS · APACHE-2.0',
      'get.title': 'Install <span class="accent">in seconds.</span>',
      'get.lead': 'Prebuilt wheels for macOS, Linux, and Windows. Only numpy and xarray required.',
      'cli.head': '18 PURE-RUST CLI SUBCOMMANDS (GRIBX)',
      'cli.desc': 'Zero-subprocess binary entrypoints installed alongside the Python wheel for header inspection, filtering, repacking, catalog indexing, and NetCDF conversion:',
      'get.pkgHead': 'PYTHON PACKAGE',
      'get.extraDesc': 'Self-contained Rust wheel (&lt;=3.5 MiB) with embedded ecCodes 2.51.0 WMO &amp; MARS tables — zero C libraries or external binaries required.',
      'get.resHead': 'RESOURCES',
      'get.resDesc': 'Explore API references, guides, and release wheels on Read the Docs and GitHub.',
      'get.atlasBtn': 'ARCHITECTURE ATLAS ↗',
      'get.docsBtn': 'DOCUMENTATION →',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.ecosystem': 'SKYBORN ECOSYSTEM',
      'foot.copy': 'GRIBX · APACHE-2.0 · SKYBORN-ORG',
      'foot.atlas': 'ATLAS',
      'foot.docs': 'DOCS',
      'foot.issues': 'ISSUES'
    },
    zh: {
      'skip.main': '跳至主要内容',
      'nav.gribx': 'GRIBX',
      'nav.highlights': '核心特性',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.formats': '格式支持',
      'nav.getit': '快速安装',
      'nav.docs': '文档',
      'nav.atlas': '架构图谱',
      'nav.more': '更多',
      'eye.gribx': '01 / GRIBX',
      'eye.gribxMeta': '纯 RUST 内核 · GRIB1 & GRIB2 · V0.9.1',
      'hero.title': '气象栅格数据，<span class="accent">纯 Rust 原生读写</span>。',
      'hero.sub': '无需安装 C 库与 .idx 文件，纯 Rust 原生透明读取 GRIB1/GRIB2 及 .zip/.tar/.gz/.zst 归档至 NumPy、xarray（支持 open_datatree 与 CF-1.8 CRS）、Arrow、DLPack v1.0 与 Zarr v3 / Icechunk，通过 GribWriter、二维波谱与 quantize_bits 流式写出，并借助动态 StorageMedium 与 OS/cgroup/HPC 规划实现安全并发。',
      'hero.ctaInstall': 'PIP INSTALL GRIBX',
      'hero.ctaAtlas': '交互架构图谱 ↗',
      'hero.ctaDocs': '在线文档 ↗',
      'hero.ctaGithub': '访问 GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · MACOS · LINUX · WINDOWS',
      'hero.reelLabel': '发布宣传片 · 1080P60',
      'hero.reelMeta': '26.25 秒 · 点击控制器开启音轨',
      'hero.reelCap': '零 C 依赖（内置 ecCodes 2.51.0）、动态 StorageMedium 与 OS/cgroup/HPC 资源规划、流式 GribWriter（DataTree/波谱/quantize_bits/EncodePool）、SQLite GribCatalog + STAC v1.0、Zarr v3 Grib1Codec/Grib2Codec 与 Icechunk、DLPack v1.0（f32/f64/f16/bf16）与 Arrow C Stream、CF-1.8 CRS 注入及 38.3× 加速。',
      'eye.highlights': '02 / 核心特性',
      'eye.highlightsMeta': '零 C 依赖 · 零 .IDX 文件',
      'hl.title': '生而<span class="accent">极速。</span>',
      'hl.lead': '用独立 Rust 轮子取代繁琐的 C 库环境与磁盘索引锁竞争。',
      'hl.c1Title': '零 C 运行时依赖',
      'hl.c1Desc': '内置完整 ecCodes 2.51.0 WMO 与 MARS 参数表（MT 37/38、PDT 4.208–4.212、GDT 3.140 标志），&lt;=3.5 MiB 自包含轮子仅依赖 numpy 与 xarray。',
      'hl.c2Title': '无 .idx 索引与介质路由',
      'hl.c2Desc': '纯内存并行扫描 GRIB1/GRIB2 与 .zip/.tar/.gz/.zst 容器，动态识别 StorageMedium（SSD/HDD/网络/磁带）智能切换 mmap 与顺序读取，Linux 下启用 MADV_WILLNEED 预取。',
      'hl.c3Title': '比特级精度对齐',
      'hl.c3Desc': '在 5.53 双傅里叶、5.1、5.40000/5.40010、5.50000–5.50002、&le;64 位简单/复杂打包、5.40 JPEG2000、雷达 3.120、二十面体 3.100 与 GRIB1 grid_ieee/二阶打包（含 ldn 17/23）上验证 max_abs = 0.0。',
      'hl.c4Title': '资源规划、目录与数据湖',
      'hl.c4Desc': '零子进程探测 OS/cgroup/HPC 与 StorageMedium（probe_system_memory、probe_storage_medium），u128 预算规划（resource_budget + FullPos、chunks=&quot;plan&quot;、HostLease），导出 Zarr v3 Grib1Codec/Grib2Codec、零 I/O ManifestStore、Icechunk 提交与 STAC v1.0，并支持 SigV4/obstore/fsspec 云端 ZIP 范围读取。',
      'hl.c5Title': '流式 GribWriter 与波谱写出',
      'hl.c5Desc': '通过 GribWriter（支持 Dataset/DataTree）与并行 EncodePool 实现原子/追加流式写出，支持无模板 GridSpec 投影构造、多报文模板克隆、尾数 quantize_bits 量化、波谱 PDT 4.99–4.104 与 Section 3.1000–3.1200 及全系列 GRIB1/GRIB2 编码。',
      'hl.c6Title': 'DataTree、DLPack 与 18 条 CLI',
      'hl.c6Desc': '支持 open_datatree、values_dtype=&quot;auto&quot;、disambiguate_unknown、非结构化 clat/clon 坐标、CF-1.8 CRS + WKT2、零拷贝 DLPack v1.0（f32/f64/f16/bf16）与 Arrow C Stream、二阶/J2K 局部跳转解码、TTY 预览保护与 18 个零子进程 CLI 命令（含 from-netcdf、doctor 与 probe-remote）。',
      'eye.benchmarks': '03 / 性能基准',
      'eye.benchmarksMeta': '比特对齐 · MAX_ABS = 0.0 · 26 线程',
      'bench.title': '提速 38 倍，<span class="accent">内存更低。</span>',
      'bench.lead': '基于 26 核 Intel Xeon Gold 5320（Linux x86_64）实测 465 MiB 至 3.63 GiB 多网格 GRIB 文件，零 .idx 写入。',
      'btab.workload': '测试负载',
      'btab.gribx': 'gribx',
      'btab.cold': 'cfgrib 冷读',
      'btab.warm': 'cfgrib 热读',
      'btab.rss': '峰值内存',
      'btab.speedup': '加速比',
      'eye.code': '04 / 代码示例',
      'eye.codeMeta': '读取 · 多网格拆分 · 写出 GRIB2',
      'code.title': '简洁直观的 <span class="accent">Python 接口。</span>',
      'code.lead': '原生支持 xarray 读取、多网格超立方体自动拆分与 GRIB2 编码写出。',
      'tab.read': 'xarray 读取',
      'tab.multigrid': '多网格拆分',
      'tab.write': '写出 GRIB2',
      'tab.batch': '资源规划与批量容错',
      'btn.copy': '复制',
      'btn.copied': '已复制',
      'btn.copyFailed': '复制失败',
      'status.copied': '已复制到剪贴板',
      'status.copyFailed': '复制失败',
      'aria.brandHome': 'gribx 首页',
      'aria.primaryNav': '主导航',
      'aria.contrastToggle': '切换高对比度模式',
      'aria.themeToggle': '切换深浅色主题',
      'aria.langSwitch': '语言切换',
      'aria.mobileNav': '切换导航菜单',
      'aria.moreNav': '更多导航链接',
      'aria.promoVideo': 'gribx 发布宣传片视频',
      'aria.benchTable': '性能基准对比表',
      'aria.codeTabs': '代码示例',
      'aria.sectionShortcuts': '章节快捷导航',
      'aria.scrollRuler': '页面滚动标尺',
      'aria.ecosystemNav': 'Skyborn 生态',
      'eye.formats': '05 / 格式支持',
      'eye.formatsMeta': 'GRIB1 & GRIB2 · WMO 规范',
      'fmt.title': '打包模板与 <span class="accent">投影网格。</span>',
      'fmt.lead': '纯 Rust 原生覆盖主流 WMO 网格投影、球谐系数与压缩编码模板。',
      'fmt.packHead': '数据打包模板',
      'fmt.gridHead': '网格投影几何',
      'guide.quickstart': '安装预编译轮子、使用 xarray 读取多网格 GRIB 数据集、批量解码与写出 GRIB2。',
      'guide.arch': '4 大纯 Rust Crate 架构分层、内置 ecCodes 注册表、GribJump 与零 C 编解码器。',
      'guide.planner': '动态 resource_budget() 预算控制、流式 GribWriter、SQLite GribCatalog 与虚拟引用。',
      'atlas.eyebrow': '交互式架构全景图谱',
      'atlas.title': '在交互式蓝图中探索 4 大 Rust Crate、WMO 模板、GribJump、GribWriter 与 18 条 CLI',
      'atlas.desc': '在可缩放迷宫蓝图中检视 Crate 依赖通路、GRIB1/GRIB2 编解码器、GribCatalog、资源规划器预算及 Polytope/Arrow 桥接。',
      'atlas.btn': '打开交互架构图谱 ↗',
      'eye.getit': '06 / 快速安装',
      'eye.getitMeta': 'PYPI · 在线文档 · APACHE-2.0',
      'get.title': '几秒即可 <span class="accent">安装就绪。</span>',
      'get.lead': '提供 macOS、Linux 与 Windows 预编译轮子，仅需 numpy 与 xarray。',
      'cli.head': '18 条纯 RUST CLI 子命令（GRIBX）',
      'cli.desc': '随 Python 轮子一并安装的零子进程原生命令行工具，覆盖报文检视、规则过滤、重打包、目录索引与 NetCDF 互转：',
      'get.pkgHead': 'PYTHON 安装包',
      'get.extraDesc': '&lt;=3.5 MiB 自包含纯 Rust 轮子，内置完整 ecCodes 2.51.0 WMO 与 MARS 参数表，无需安装任何 C 库或外部二进制依赖。',
      'get.resHead': '文档与源码',
      'get.resDesc': '在 Read the Docs 查阅完整 API 文档，或在 GitHub 获取发布版本。',
      'get.atlasBtn': '交互架构图谱 ↗',
      'get.docsBtn': '阅读文档 ↗',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.ecosystem': 'SKYBORN 生态',
      'foot.copy': 'GRIBX · APACHE-2.0 · SKYBORN-ORG',
      'foot.atlas': '架构图谱',
      'foot.docs': '在线文档',
      'foot.issues': '问题反馈'
    }
  };

  var CODE_SNIPPETS = {
    read: {
      code: [
        'import gribx',
        'import xarray as xr',
        '',
        '# Lazy FieldList with Rust sel() pushdown + transparent .zst archive & CF-1.8 CRS',
        'fl = gribx.open_fieldlist("forecast_levels.grib.zst").sel(param="t", levtype="pl", levelist=[500, 850])',
        'ds = gribx.open_dataset("forecast_levels.grib.zst", values_dtype="auto", disambiguate_unknown=True, cf_grid_mapping=True)',
        'dt = gribx.open_datatree("multi_grid.grib")',
        '',
        '# Polytope polygon / 4D trajectory extraction & JumpPlan nearest_points (with LSM)',
        'poly = gribx.extract_polygon("forecast_levels.grib", [(20.0, 100.0), (45.0, 100.0), (45.0, 130.0), (20.0, 130.0)])',
        'traj = gribx.extract_trajectory("forecast_levels.grib", [(39.9, 116.4, "2024-01-01T00:00:00", 500)])',
        'pts = gribx.nearest_points("forecast_levels.grib", 39.9, 116.4, k=4, lsm="lsm.grib")',
        '',
        '# Zero-copy DLPack v1.0 (f32/f64/f16/bf16), Arrow C Data/Stream & compact MaskedArray decode',
        'dl_buf = gribx.decode_dlpack("forecast_levels.grib", 0)',
        'arrow_arr = gribx.decode_arrow("forecast_levels.grib", 0)',
        'schema_cap, array_cap = arrow_arr.__arrow_c_array__()',
        'arrow_stream = gribx.decode_arrow_stream("forecast_levels.grib")',
        'masked = gribx.decode_masked("forecast_levels.grib", 0)'
      ].join('\n'),
      footEn: 'Transparently decodes .zip/.tar/.grib.gz/.grib.zst containers, opens xarray.DataTree with values_dtype="auto", injects CF-1.8 grid_mapping/WKT2 CRS, and exports zero-copy DLPack v1.0 (f32/f64/f16/bf16) & Arrow C Data/Stream tensors.',
      footZh: '透明读取 .zip/.tar/.grib.gz/.grib.zst 归档容器，支持 open_datatree 与 values_dtype="auto"、CF-1.8 CRS 坐标注入、JumpPlan 几何提取及零拷贝 DLPack v1.0（f32/f64/f16/bf16）/ Arrow C Stream 张量输出。'
    },
    multigrid: {
      code: [
        'import gribx',
        '',
        '# Opt-in persistent SQLite catalog with Rayon scanner, SQL pushdown & STAC v1.0 export',
        'cat = gribx.GribCatalog.build("runs/", "catalog.sqlite")',
        'ds_cat = cat.open_dataset(where={"shortName": "t", "level": 500})',
        'stac_col = cat.to_stac_collection(collection_id="era5-runs")',
        '',
        '# Multi-grid split, Zarr v3 ManifestStore & transactional Icechunk commits',
        'datasets = gribx.open_datasets("multi_grid.grib")',
        'store = gribx.to_zarr_manifest_store("runs/*.grib2")',
        'commit = gribx.commit_to_icechunk(store, "icechunk_repo/")',
        'mf = gribx.open_mfdataset("runs/*.grib2", parallel=True, chunks="auto")',
        '',
        '# Remote HTTP Range pull & selective raw-byte download (.index / .idx / stride_bytes)',
        'ds_remote, jstats = gribx.open_remote_with_stats(',
        '    "https://example.org/forecast.grib2",',
        '    filter_by_keys={"shortName": "t", "level": 500},',
        '    lat_slice=(20.0, 45.0),',
        '    lon_slice=(100.0, 130.0),',
        ')',
        'dl_stats = gribx.download_remote_grib(',
        '    "https://example.org/daily_archive.grb2",',
        '    "subset_t_500.grb2",',
        '    filter_by_keys={"shortName": "t", "level": 500},',
        '    stride_bytes="auto",',
        ')'
      ].join('\n'),
      footEn: 'Combines SQLite GribCatalog + STAC v1.0 export, Zarr v3 ManifestStore & Icechunk commits, ByteRangeSource coalesced HTTP Range pulls, and Dask-safe multi-file loading.',
      footZh: '结合 SQLite GribCatalog 与 STAC v1.0 导出、Zarr v3 ManifestStore 与 Icechunk 事务提交、HTTP Range 合并拉取及 Dask 安全分块加载。'
    },
    write: {
      code: [
        'import gribx',
        'import xarray as xr',
        '',
        'ds = xr.open_dataset("forecast_levels.grib", engine="gribx")',
        '',
        '# Pure-Rust GRIB2: simple, complex/SPD, ieee, jpeg (5.40), png, ccsds, spectral_ieee (5.50000), log, RLE',
        'gribx.to_grib(ds, "output.grib2", packing="ccsds", bits_per_value=16)',
        '',
        '# Bundle compatible submessages or write GRIB1 (grid_simple, grid_ieee, grid_second_order, spectral_*)',
        'gribx.to_grib(ds, "bundled.grib2", bundle_submessages=True)',
        'gribx.to_grib(ds, "legacy.grib1", edition=1, packing="grid_second_order")',
        '',
        '# Streaming GribWriter with EncodePool (num_threads, wavefront_bytes) & mantissa quantize_bits',
        'with gribx.GribWriter(',
        '    "streamed.grib2", template="ref.grib2", packing="ccsds",',
        '    quantize_bits=12, num_threads=4, wavefront_bytes=16 * 1024**2,',
        ') as writer:',
        '    writer.write_array(ds["t"])',
        '    writer.write_batch([(vals_500, {"shortName": "t", "level": 500})])',
        '',
        '# Also supports wave spectra PDTs 4.99-4.104, Section 3.1000-3.1200 & cfgrib-style grib_keys',
        'gribx.to_grib(ds, "output_spd.grib2", grib_keys={"packingType": "grid_complex_spatial_differencing"})'
      ].join('\n'),
      footEn: 'Supports streaming atomic/append writes via GribWriter & parallel EncodePool, quantize_bits, wave spectra PDTs 4.99–4.104, Section 3.1000–3.1200, multi-message template cloning, GRIB1, and GRIB2.',
      footZh: '支持 GribWriter 与并行 EncodePool 流式写出、quantize_bits 尾数量化、波谱 PDT 4.99–4.104、Section 3.1000–3.1200、多报文模板克隆及 GRIB1/GRIB2 全系列编码。'
    },
    batch: {
      code: [
        'import gribx',
        '',
        '# Dynamic OS/cgroup/HPC & StorageMedium planner + zero-coupling FullPos budget interop',
        'mem = gribx.probe_system_memory()',
        'storage = gribx.probe_storage_medium("runs/")',
        'plan = gribx.plan_io_budget(message_count=200, points_per_message=1_038_240)',
        'with gribx.resource_budget(plan, low_ram_ceiling_bytes=32 * 1024**3):',
        '    mf = gribx.open_mfdataset("runs/*.grib2", parallel=True, chunks="plan")',
        '',
        '# Pure-Rust validation (structural + strict Section 7), MARS filtering, repacking & compare',
        'val = gribx.check_grib("era5_24h.grib2", strict=True)',
        'gribx.filter_grib("era5_24h.grib2", where="date=20240101/to/20240103/by/1,levtype=pl,levelist=500/850")',
        'gribx.repack_grib("in.grib2", "out_ccsds.grib2", packing="grid_ccsds", bits_per_value=16)',
        'rep = gribx.compare_grib("in.grib2", "out_ccsds.grib2", atol=1e-4)',
        'print("Valid:", val["valid"], "Equal:", rep["is_equal"], "max_abs:", rep["global_max_abs"])'
      ].join('\n'),
      footEn: 'Scopes memory/thread/wavefront & StorageMedium budgets across Rust & Python (including FullPos plans & GRIBX_*/SKYBORN_*/FULLPOS_* env vars), plus the 18-command `gribx` CLI (`info`, `doctor`, `probe-remote`, `catalog`, `ls`, `dump`, `copy`, `filter`, `compare`, `repack`, `nearest`, `count`, `set`, `get-data`, `stats`, `to-netcdf`, `from-netcdf`, `validate`) with TTY preview guards.',
      footZh: '支持跨 Rust 与 Python 的线程/波前及 StorageMedium 介质预算作用域（兼容 FullPos 计划与环境变量），并同步提供带 TTY 预览保护的 18 个零子进程 `gribx` CLI 命令（含 `from-netcdf`、`doctor` 与 `probe-remote`）。'
    }
  };

  function getSavedLang() {
    try {
      var saved = localStorage.getItem('gribx-lang');
      return saved === 'zh' ? 'zh' : 'en';
    } catch (e) {
      return 'en';
    }
  }

  var state = {
    lang: getSavedLang(),
    theme: document.documentElement.getAttribute('data-theme') || 'light',
    contrast: document.documentElement.getAttribute('data-contrast') === 'high' ? 'high' : 'standard',
    tab: 'read',
    activeSectionIdx: 0
  };

  var desktopMQ = window.matchMedia ? window.matchMedia('(min-width: 1024px)') : null;
  var isDraggingRuler = false;

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightPython(src) {
    return src
      .split('\n')
      .map(function (line) {
        var commentIdx = -1;
        var inQuote = false;
        var quoteChar = '';
        for (var i = 0; i < line.length; i++) {
          var ch = line[i];
          if (inQuote) {
            if (ch === quoteChar && line[i - 1] !== '\\') {
              inQuote = false;
            }
          } else {
            if (ch === '"' || ch === "'") {
              inQuote = true;
              quoteChar = ch;
            } else if (ch === '#') {
              commentIdx = i;
              break;
            }
          }
        }
        var codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        var cmtPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

        var html = escapeHtml(codePart)
          .replace(/(&quot;|")([^"]*?)(\1)|'([^']*?)'/g, function (m) {
            return '<span class="syn-str">' + m + '</span>';
          })
          .replace(/\b(import|from|as|for|in|if|with|True|False|None)\b/g, '<span class="syn-kw">$1</span>')
          .replace(/\b(open_dataset|open_datasets|open_datatree|open_file|open_fieldlist|open_fieldset|open_mfdataset|open_remote|open_remote_async|open_remote_with_stats|download_remote_grib|download_remote_grib_async|probe_remote_index|probe_remote_index_async|to_zarr_manifest_store|commit_to_icechunk|to_stac_collection|extract_points|extract_polygon|extract_trajectory|nearest_points|decode_arrow|decode_arrow_stream|extract_points_arrow_stream|decode_compact|decode_dlpack|decode_masked|check_grib|filter_grib|repack_grib|compare_grib|to_grib|to_xarray|sel|build|query|write_batch|write_array|probe_system_memory|probe_storage_medium|plan_io_budget|plan_worker_pool|resource_budget|plan_dataset_chunks|acquire_host_lease|GribIndex|FieldList|GribWriter|GribCatalog|open|metadata|decode_batch|load|print|enumerate)\b/g, '<span class="syn-fn">$1</span>');

        if (cmtPart) {
          html += '<span class="syn-cmt">' + escapeHtml(cmtPart) + '</span>';
        }
        return html;
      })
      .join('\n');
  }

  function applyTheme(theme) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', state.theme);
    try {
      localStorage.setItem('gribx-theme', state.theme);
      localStorage.setItem('gribx-atlas-theme', state.theme);
    } catch (e) {}

    var benchPlate = document.getElementById('bench-plate');
    if (benchPlate) {
      benchPlate.src = state.theme === 'dark' ? 'assets/benchmarks-dark.svg' : 'assets/benchmarks.svg';
    }

    var icon = document.getElementById('theme-icon');
    if (icon) {
      icon.textContent = state.theme === 'dark' ? '☀' : '◐';
    }
    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.setAttribute('aria-pressed', state.theme === 'dark' ? 'true' : 'false');
    }
  }

  function applyContrast(contrast, persist) {
    var isHigh = contrast === 'high';
    state.contrast = isHigh ? 'high' : 'standard';
    if (persist) {
      document.documentElement.setAttribute('data-contrast', state.contrast);
      try {
        localStorage.setItem('gribx-contrast', state.contrast);
      } catch (e) {}
    } else if (isHigh) {
      document.documentElement.setAttribute('data-contrast', 'high');
    }
    var btn = document.getElementById('contrast-toggle');
    if (btn) {
      btn.setAttribute('aria-pressed', isHigh ? 'true' : 'false');
    }
    if (navOverflowController) {
      navOverflowController.update();
    }
  }

  function applyLanguage(lang) {
    state.lang = lang === 'zh' ? 'zh' : 'en';
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
    try {
      localStorage.setItem('gribx-lang', state.lang);
    } catch (e) {}

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var ariaNodes = document.querySelectorAll('[data-i18n-aria]');
    for (var j = 0; j < ariaNodes.length; j++) {
      var ariaKey = ariaNodes[j].getAttribute('data-i18n-aria');
      if (dict[ariaKey] !== undefined) {
        ariaNodes[j].setAttribute('aria-label', dict[ariaKey]);
      }
    }

    var titleNodes = document.querySelectorAll('[data-i18n-title]');
    for (var k = 0; k < titleNodes.length; k++) {
      var titleKey = titleNodes[k].getAttribute('data-i18n-title');
      if (dict[titleKey] !== undefined) {
        titleNodes[k].setAttribute('title', dict[titleKey]);
      }
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', state.lang === 'en');
      zhBtn.classList.toggle('is-active', state.lang === 'zh');
      enBtn.setAttribute('aria-pressed', state.lang === 'en' ? 'true' : 'false');
      zhBtn.setAttribute('aria-pressed', state.lang === 'zh' ? 'true' : 'false');
    }

    renderCodeTab(state.tab);
    updateRulerLabelsLanguage();
    updateSectionMarks();
    updateRuler();
    if (navOverflowController) {
      navOverflowController.update();
    }
  }

  function renderCodeTab(tabName) {
    if (!CODE_SNIPPETS[tabName]) {
      tabName = 'read';
    }
    state.tab = tabName;

    var tabs = document.querySelectorAll('.code-tab');
    var activeTabId = '';
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute('data-tab') === tabName;
      tabs[i].classList.toggle('is-active', active);
      tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
      tabs[i].setAttribute('tabindex', active ? '0' : '-1');
      if (active && tabs[i].id) {
        activeTabId = tabs[i].id;
      }
    }

    var panel = document.getElementById('code-tabpanel');
    if (panel && activeTabId) {
      panel.setAttribute('aria-labelledby', activeTabId);
    }

    var snippet = CODE_SNIPPETS[tabName];
    var display = document.getElementById('code-display');
    var foot = document.getElementById('code-foot');
    if (display) {
      display.innerHTML = highlightPython(snippet.code);
    }
    if (foot) {
      foot.textContent = state.lang === 'zh' ? snippet.footZh : snippet.footEn;
    }
  }

  function fallbackCopyText(text) {
    if (
      typeof document === 'undefined' ||
      !document.createElement ||
      !document.body ||
      typeof document.execCommand !== 'function'
    ) {
      return false;
    }
    var textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.top = '-9999px';
    textarea.style.left = '-9999px';
    textarea.style.opacity = '0';
    var prevFocus = document.activeElement;
    document.body.appendChild(textarea);
    try {
      textarea.focus();
      textarea.select();
      if (typeof textarea.setSelectionRange === 'function') {
        textarea.setSelectionRange(0, text.length);
      }
      return Boolean(document.execCommand('copy'));
    } catch (e) {
      return false;
    } finally {
      if (textarea.parentNode) {
        textarea.parentNode.removeChild(textarea);
      }
      if (prevFocus && typeof prevFocus.focus === 'function') {
        try {
          prevFocus.focus();
        } catch (e) {}
      }
    }
  }

  function announceStatus(msg) {
    var el = document.getElementById('a11y-status');
    if (!el || !msg) {
      return;
    }
    if (el._liveTimer) {
      window.clearTimeout(el._liveTimer);
    }
    el.textContent = '';
    el._liveTimer = window.setTimeout(function () {
      el.textContent = msg;
      el._liveTimer = 0;
    }, 20);
  }

  function copyWithFeedback(btn, text) {
    if (!btn || !text) {
      return;
    }
    var orig = I18N[state.lang]['btn.copy'];
    var copied = I18N[state.lang]['btn.copied'];
    var copyFailed = I18N[state.lang]['btn.copyFailed'];

    function flash(labelKey, fallbackLabel) {
      if (btn._copyTimer) {
        window.clearTimeout(btn._copyTimer);
      }
      btn.textContent = (I18N[state.lang] && I18N[state.lang][labelKey]) || fallbackLabel;
      btn._copyTimer = window.setTimeout(function () {
        btn.textContent = (I18N[state.lang] && I18N[state.lang]['btn.copy']) || orig;
        btn._copyTimer = 0;
      }, 1400);
    }

    function onSuccess() {
      flash('btn.copied', copied);
      announceStatus((I18N[state.lang] && I18N[state.lang]['status.copied']) || copied);
    }

    function onFailure() {
      flash('btn.copyFailed', copyFailed);
      announceStatus((I18N[state.lang] && I18N[state.lang]['status.copyFailed']) || copyFailed);
    }

    function tryFallback() {
      if (fallbackCopyText(text)) {
        onSuccess();
      } else {
        onFailure();
      }
    }

    if (
      typeof navigator !== 'undefined' &&
      navigator.clipboard &&
      typeof navigator.clipboard.writeText === 'function'
    ) {
      try {
        var result = navigator.clipboard.writeText(text);
        if (result && typeof result.then === 'function') {
          result.then(onSuccess, tryFallback);
        } else {
          onSuccess();
        }
      } catch (e) {
        tryFallback();
      }
    } else {
      tryFallback();
    }
  }

  /* ========================================================================
     Interactive Right-Hand Vertical Scroll Ruler
     ======================================================================== */

  var rulerState = {
    normalPxPerPct: 64,
    currentPxPerPct: 64,
    targetPxPerPct: 64,
    pad: 14,
    topbarH: 48,
    zoomRaf: 0,
    dragLerpRaf: 0,
    dragTargetScrollY: 0,
    dragCurrentScrollY: 0,
    dragPointerY: null,
    scrollIdleTimer: 0,
    isScrubbing: false,
    activePointerId: null,
    digits: [],
    sectionMarks: [],
    sectionProgs: [],
    anchorBtns: []
  };

  function buildOdometer() {
    var odo = document.getElementById('ruler-odometer');
    if (!odo) {
      return;
    }
    odo.innerHTML = '';
    rulerState.digits = [];

    for (var col = 0; col < 3; col++) {
      var box = document.createElement('span');
      box.className = 'odo-digit';
      var strip = document.createElement('span');
      strip.className = 'odo-strip';
      for (var n = 0; n <= 9; n++) {
        var cell = document.createElement('span');
        cell.textContent = String(n);
        strip.appendChild(cell);
      }
      box.appendChild(strip);
      odo.appendChild(box);
      rulerState.digits.push(strip);
    }

    var pct = document.createElement('span');
    pct.textContent = '%';
    odo.appendChild(pct);
  }

  function setOdometer(pctInt) {
    var clamped = Math.max(0, Math.min(100, pctInt));
    var str = String(clamped).padStart(3, '0');
    for (var i = 0; i < 3; i++) {
      var digit = parseInt(str[i], 10);
      if (rulerState.digits[i]) {
        rulerState.digits[i].style.transform = 'translateY(' + (-digit * 12) + 'px)';
      }
    }
  }

  function buildRulerTape() {
    var tape = document.getElementById('ruler-tape');
    if (!tape) {
      return;
    }
    tape.innerHTML = '';
    rulerState.sectionMarks = [];

    tape.style.setProperty('--ruler-step', rulerState.currentPxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * rulerState.currentPxPerPct + 40) + 'px';

    for (var i = 0; i <= 100; i++) {
      var isMajor = i % 5 === 0;
      var tick = document.createElement('div');
      tick.className = 'ruler-tick ' + (isMajor ? 'ruler-tick--major' : 'ruler-tick--minor');
      tick.style.setProperty('--i', String(i));

      if (isMajor) {
        var num = document.createElement('span');
        num.className = 'ruler-tick-num';
        num.textContent = String(i);
        tick.appendChild(num);
      }
      tape.appendChild(tick);
    }

    for (var s = 0; s < SECTIONS.length; s++) {
      var mark = document.createElement('div');
      mark.className = 'ruler-section-mark';
      tape.appendChild(mark);
      rulerState.sectionMarks.push(mark);
    }
  }

  function buildRulerLabels() {
    var container = document.getElementById('ruler-labels');
    if (!container) {
      return;
    }
    container.innerHTML = '';
    rulerState.anchorBtns = [];

    for (var i = 0; i < SECTIONS.length; i++) {
      (function (idx, sec) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ruler-anchor';
        btn.setAttribute('data-section-target', sec.id);
        btn.textContent = state.lang === 'zh' ? sec.zh : sec.en;
        var suppressClick = false;
        var suppressClickTimer = 0;

        btn.addEventListener('click', function () {
          if (suppressClick) {
            suppressClick = false;
            if (suppressClickTimer) {
              window.clearTimeout(suppressClickTimer);
              suppressClickTimer = 0;
            }
            return;
          }
          var target = document.getElementById(sec.id);
          if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
        });

        btn.addEventListener('pointerdown', function (e) {
          if (e.button !== 0) {
            return;
          }
          suppressClick = false;
          if (suppressClickTimer) {
            window.clearTimeout(suppressClickTimer);
            suppressClickTimer = 0;
          }
          var startY = e.clientY;
          var promoted = false;
          var rulerEl = document.getElementById('scroll-ruler');
          var holdTimer = window.setTimeout(function () {
            promoted = true;
            suppressClick = true;
            enterScrubMode(e.pointerId, rulerEl || btn);
            scrollFromPointer(startY);
          }, 180);

          function onMove(ev) {
            if (!promoted && Math.abs(ev.clientY - startY) >= 5) {
              promoted = true;
              suppressClick = true;
              window.clearTimeout(holdTimer);
              enterScrubMode(ev.pointerId, rulerEl || btn);
            }
            if (promoted) {
              scrollFromPointer(ev.clientY);
            }
          }

          function onUp() {
            window.clearTimeout(holdTimer);
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            window.removeEventListener('pointercancel', onUp);
            if (promoted) {
              exitScrubMode(rulerEl || btn);
              suppressClickTimer = window.setTimeout(function () {
                suppressClick = false;
                suppressClickTimer = 0;
              }, 0);
            }
          }

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
          window.addEventListener('pointercancel', onUp);
        });
        container.appendChild(btn);
        rulerState.anchorBtns.push(btn);
      })(i, SECTIONS[i]);
    }
  }

  function updateRulerLabelsLanguage() {
    for (var i = 0; i < rulerState.anchorBtns.length; i++) {
      var sec = SECTIONS[i];
      rulerState.anchorBtns[i].textContent = state.lang === 'zh' ? sec.zh : sec.en;
    }
  }

  function getMaxScroll() {
    return Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  }

  function updateSectionMarks() {
    var maxScroll = getMaxScroll();
    var offset = 84; // sticky topbar (48) + eyebrow (36)
    var track = document.getElementById('ruler-track');
    var trackH = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    var pad = rulerState.pad;
    var usable = Math.max(1, trackH - 2 * pad);
    var minY = rulerState.topbarH + 20;
    var maxY = window.innerHeight - 20;
    var lastY = minY - 28;

    rulerState.sectionProgs = [];
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      var mark = rulerState.sectionMarks[i];
      var btn = rulerState.anchorBtns[i];
      if (!el || !mark) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY - (i === 0 ? 48 : offset);
      var prog = Math.max(0, Math.min(1, top / maxScroll));
      rulerState.sectionProgs[i] = prog;
      mark.style.setProperty('--prog', prog.toFixed(6));

      if (btn) {
        var rawY = rulerState.topbarH + pad + prog * usable;
        var y = Math.max(minY, Math.max(lastY + 28, Math.min(maxY, rawY)));
        lastY = y;
        btn.style.setProperty('--scrub-y', y.toFixed(1) + 'px');
      }
    }
  }

  function updateActiveSection() {
    if (SECTIONS.length === 0) {
      return;
    }
    var probe = window.scrollY + 140;
    var activeIdx = 0;
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      if (!el) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY;
      if (probe >= top) {
        activeIdx = i;
      }
    }
    state.activeSectionIdx = activeIdx;

    var navLinks = document.querySelectorAll('.nav-link[data-section]');
    for (var n = 0; n < navLinks.length; n++) {
      var isMatch = navLinks[n].getAttribute('data-section') === SECTIONS[activeIdx].id;
      navLinks[n].classList.toggle('is-active', isMatch);
    }

    for (var b = 0; b < rulerState.anchorBtns.length; b++) {
      var btn = rulerState.anchorBtns[b];
      var isActive = b === activeIdx;
      btn.classList.toggle('is-active', isActive);
      btn.classList.toggle('is-split-bottom', b === activeIdx + 1);
      if (isActive) {
        btn.setAttribute('aria-current', 'location');
      } else {
        btn.removeAttribute('aria-current');
      }
    }
  }

  function getOverviewPxPerPct() {
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    return Math.max(2.0, (H - 2 * rulerState.pad) / 100);
  }

  function updateRuler() {
    var isDesktop = desktopMQ ? desktopMQ.matches : window.innerWidth >= 1024;
    document.documentElement.setAttribute('data-ruler', isDesktop ? 'on' : 'off');
    if (!isDesktop) {
      updateActiveSection();
      return;
    }

    var track = document.getElementById('ruler-track');
    var needle = document.getElementById('ruler-needle');
    var scrubBar = document.getElementById('ruler-scrub-bar');
    var tape = document.getElementById('ruler-tape');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !needle || !tape || !band || !rulerEl) {
      updateActiveSection();
      return;
    }

    var maxScroll = getMaxScroll();
    var p = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    var trackH = track.clientHeight || Math.max(240, window.innerHeight - rulerState.topbarH);
    var usable = Math.max(1, trackH - 2 * rulerState.pad);

    var y = rulerState.pad + p * usable;
    needle.style.top = y.toFixed(1) + 'px';

    var step = rulerState.currentPxPerPct;
    tape.style.setProperty('--ruler-step', step.toFixed(3) + 'px');
    tape.style.height = (100 * step + 40) + 'px';
    tape.style.transform = 'translateY(' + (y - 100 * p * step).toFixed(2) + 'px)';

    var viewFrac = Math.min(1, window.innerHeight / Math.max(window.innerHeight, document.documentElement.scrollHeight));
    var bandH = Math.max(32, Math.min(usable * 0.42, viewFrac * usable));
    var bandTop = Math.max(0, Math.min(trackH - bandH, y - bandH * p));
    band.style.top = bandTop.toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    var scrubY = null;
    if (scrubBar) {
      var barY = rulerState.isScrubbing && rulerState.dragPointerY !== null
        ? rulerState.dragPointerY
        : Math.min(trackH - 2, bandTop + bandH);
      scrubY = Math.max(2, Math.min(trackH - 2, barY));
      scrubBar.style.top = scrubY.toFixed(1) + 'px';
    }

    var odo = document.getElementById('ruler-odometer');
    if (odo) {
      var collidesScrub = scrubY !== null && scrubY >= y - 2 && scrubY <= y + 22;
      var nearBottom = y > trackH - 26;
      odo.classList.toggle('is-flipped', (collidesScrub || nearBottom) && y >= 22);
    }

    var pctInt = Math.round(p * 100);
    setOdometer(pctInt);
    rulerEl.setAttribute('aria-valuenow', String(pctInt));
    updateActiveSection();
  }

  function stepZoom() {
    var diff = rulerState.targetPxPerPct - rulerState.currentPxPerPct;
    if (Math.abs(diff) < 0.08) {
      rulerState.currentPxPerPct = rulerState.targetPxPerPct;
      rulerState.zoomRaf = 0;
      updateRuler();
      return;
    }
    rulerState.currentPxPerPct += diff * 0.28;
    updateRuler();
    rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
  }

  function animateZoomTo(target) {
    rulerState.targetPxPerPct = target;
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
    }
  }

  function enterScrubMode(pointerId, captureEl) {
    if (rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = true;
    isDraggingRuler = true;
    rulerState.dragTargetScrollY = window.scrollY;
    rulerState.dragCurrentScrollY = window.scrollY;
    rulerState.dragPointerY = null;
    rulerState.activePointerId = pointerId;
    if (captureEl && captureEl.setPointerCapture && pointerId != null) {
      try { captureEl.setPointerCapture(pointerId); } catch (e) {}
    }
    document.documentElement.setAttribute('data-ruler-scrub', 'on');
    document.documentElement.classList.add('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.add('is-dragging');
    }
    updateSectionMarks();
    animateZoomTo(getOverviewPxPerPct());
  }

  function exitScrubMode(captureEl) {
    if (!rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = false;
    isDraggingRuler = false;
    rulerState.dragPointerY = null;
    if (rulerState.dragLerpRaf) {
      window.cancelAnimationFrame(rulerState.dragLerpRaf);
      rulerState.dragLerpRaf = 0;
    }
    if (captureEl && captureEl.releasePointerCapture && rulerState.activePointerId != null) {
      try { captureEl.releasePointerCapture(rulerState.activePointerId); } catch (e) {}
    }
    rulerState.activePointerId = null;
    document.documentElement.removeAttribute('data-ruler-scrub');
    document.documentElement.classList.remove('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.remove('is-dragging');
    }
    animateZoomTo(rulerState.normalPxPerPct);
  }

  function stepDragLerp() {
    rulerState.dragLerpRaf = 0;
    if (!rulerState.isScrubbing) {
      return;
    }
    var target = rulerState.dragTargetScrollY;
    var diff = target - rulerState.dragCurrentScrollY;
    if (Math.abs(diff) < 0.75) {
      rulerState.dragCurrentScrollY = target;
    } else {
      rulerState.dragCurrentScrollY += diff * 0.24;
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    window.scrollTo({
      top: rulerState.dragCurrentScrollY,
      behavior: 'auto'
    });
    updateRuler();
  }

  function scrollFromPointer(clientY) {
    var track = document.getElementById('ruler-track');
    if (!track) {
      return;
    }
    var rect = track.getBoundingClientRect();
    var pad = rulerState.pad;
    var usable = Math.max(1, rect.height - 2 * pad);
    var rel = Math.max(0, Math.min(1, (clientY - rect.top - pad) / usable));
    rulerState.dragPointerY = clientY - rect.top;
    rulerState.dragTargetScrollY = rel * getMaxScroll();
    if (!rulerState.dragLerpRaf) {
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }

    rulerEl.addEventListener('pointerenter', function () {
      document.documentElement.setAttribute('data-ruler-hover', 'on');
    });
    rulerEl.addEventListener('pointerleave', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.removeAttribute('data-ruler-hover');
      }
    });

    rulerEl.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) {
        return;
      }
      e.preventDefault();
      enterScrubMode(e.pointerId, rulerEl);
      scrollFromPointer(e.clientY);
    });

    rulerEl.addEventListener('pointermove', function (e) {
      if (isDraggingRuler) {
        scrollFromPointer(e.clientY);
      }
    });

    function stopDrag() {
      exitScrubMode(rulerEl);
    }

    rulerEl.addEventListener('pointerup', stopDrag);
    rulerEl.addEventListener('pointercancel', stopDrag);
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('blur', stopDrag);

    rulerEl.addEventListener('keydown', function (e) {
      var step = 0;
      if (e.key === 'ArrowDown') {
        step = 120;
      } else if (e.key === 'ArrowUp') {
        step = -120;
      } else if (e.key === 'PageDown') {
        step = window.innerHeight * 0.85;
      } else if (e.key === 'PageUp') {
        step = -window.innerHeight * 0.85;
      } else if (e.key === 'Home') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
        e.preventDefault();
        return;
      } else if (e.key === 'End') {
        window.scrollTo({ top: getMaxScroll(), behavior: 'smooth' });
        e.preventDefault();
        return;
      }
      if (step !== 0) {
        e.preventDefault();
        window.scrollBy({ top: step, behavior: 'smooth' });
      }
    });
  }

  function revealAllElements() {
    var all = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < all.length; i++) {
      all[i].classList.add('is-revealed');
    }
    var allLines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < allLines.length; l++) {
      allLines[l].classList.add('is-line-revealed');
    }
  }

  function revealVisibleElements() {
    var vh = window.innerHeight || 900;
    var items = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < items.length; i++) {
      var rect = items[i].getBoundingClientRect();
      if (rect.top < vh * 0.98) {
        items[i].classList.add('is-revealed');
      }
    }
    var lines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < lines.length; l++) {
      var lRect = lines[l].getBoundingClientRect();
      if (lRect.top < vh * 0.98) {
        lines[l].classList.add('is-line-revealed');
      }
    }
  }

  function initReveal() {
    var cells = document.querySelectorAll('.hairline-grid [data-reveal], .split-grid [data-reveal]');
    for (var c = 0; c < cells.length; c++) {
      cells[c].style.setProperty('--reveal-delay', ((c % 3) * 70) + 'ms');
    }

    var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || !('IntersectionObserver' in window)) {
      revealAllElements();
      return;
    }

    document.documentElement.classList.add('js-reveal');

    var io = new IntersectionObserver(function (entries) {
      for (var i = 0; i < entries.length; i++) {
        if (entries[i].isIntersecting) {
          var t = entries[i].target;
          if (t.hasAttribute('data-reveal')) {
            t.classList.add('is-revealed');
          }
          if (t.hasAttribute('data-reveal-line')) {
            t.classList.add('is-line-revealed');
          }
          io.unobserve(t);
        }
      }
    }, { threshold: 0.06, rootMargin: '0px 0px -32px 0px' });

    var items = document.querySelectorAll('[data-reveal], .section-band[data-reveal-line]');
    for (var j = 0; j < items.length; j++) {
      io.observe(items[j]);
    }
    revealVisibleElements();
    window.setTimeout(revealVisibleElements, 250);
    window.setTimeout(revealAllElements, 1800);
  }

  function ensureRulerFrost() {
    if (!document.querySelector('.ruler-frost')) {
      var labels = document.getElementById('ruler-labels');
      if (labels && labels.parentNode) {
        var frost = document.createElement('div');
        frost.className = 'ruler-frost';
        frost.setAttribute('aria-hidden', 'true');
        labels.parentNode.insertBefore(frost, labels);
      }
    }
  }

  var navOverflowController = null;

  function initTopbarOverflow(primaryNav) {
    var overflowWrap = document.getElementById('nav-overflow');
    var moreBtn = document.getElementById('nav-more-btn');
    var morePanel = document.getElementById('nav-more-panel');
    if (!primaryNav || !overflowWrap || !moreBtn || !morePanel) {
      return null;
    }

    var allLinks = Array.prototype.slice.call(primaryNav.querySelectorAll('.nav-link'));
    if (!allLinks.length) {
      return null;
    }

    var topbarInner = primaryNav.closest ? primaryNav.closest('.topbar-inner') : null;
    var brandCell = topbarInner ? topbarInner.querySelector('.brand-cell') : null;
    var topbarRight = topbarInner ? topbarInner.querySelector('.topbar-right') : null;
    var desktopMq = window.matchMedia ? window.matchMedia('(min-width: 961px)') : null;
    var rafId = 0;

    primaryNav.classList.add('is-overflow-ready');

    function setOpen(open) {
      morePanel.hidden = !open;
      moreBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    }

    function restoreAllLinks() {
      for (var i = 0; i < allLinks.length; i++) {
        if (allLinks[i].parentNode !== primaryNav) {
          primaryNav.insertBefore(allLinks[i], overflowWrap);
        }
      }
    }

    function update() {
      if (rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }

      var activeEl = document.activeElement;
      var activeWasInNav = !!(activeEl && primaryNav.contains(activeEl));

      if (desktopMq && !desktopMq.matches) {
        setOpen(false);
        overflowWrap.hidden = true;
        restoreAllLinks();
        if (activeWasInNav && document.activeElement !== activeEl && activeEl.focus) {
          activeEl.focus({ preventScroll: true });
        }
        return;
      }

      var wasOpen = !morePanel.hidden;
      var prevHidden = overflowWrap.hidden;

      restoreAllLinks();
      overflowWrap.hidden = false;
      overflowWrap.style.visibility = 'hidden';

      var navStyle = window.getComputedStyle(primaryNav);
      var padL = parseFloat(navStyle.paddingLeft) || 0;
      var padR = parseFloat(navStyle.paddingRight) || 0;
      var gap = parseFloat(navStyle.columnGap || navStyle.gap) || 0;
      var innerBudget = primaryNav.clientWidth;
      if (topbarInner && brandCell && topbarRight) {
        var computedBudget = topbarInner.clientWidth - brandCell.offsetWidth - topbarRight.offsetWidth;
        if (computedBudget > 0 && computedBudget < innerBudget) {
          innerBudget = computedBudget;
        }
      }
      var avail = Math.max(0, innerBudget - padL - padR - 4);

      var widths = [];
      var totalAll = 0;
      for (var i = 0; i < allLinks.length; i++) {
        var w = Math.ceil(allLinks[i].getBoundingClientRect().width);
        widths.push(w);
        totalAll += w + (i > 0 ? gap : 0);
      }

      var moreStyle = window.getComputedStyle(overflowWrap);
      var moreMarginL = parseFloat(moreStyle.marginLeft) || 0;
      var moreW = Math.ceil(moreBtn.getBoundingClientRect().width) + moreMarginL;

      overflowWrap.style.visibility = '';

      var splitIdx = allLinks.length;
      if (totalAll > avail) {
        var budget = avail - moreW - gap;
        var used = 0;
        splitIdx = 0;
        for (var j = 0; j < allLinks.length; j++) {
          var nextUsed = j === 0 ? widths[j] : used + gap + widths[j];
          if (nextUsed <= budget) {
            used = nextUsed;
            splitIdx = j + 1;
          } else {
            break;
          }
        }
      }

      if (splitIdx < allLinks.length) {
        for (var k = splitIdx; k < allLinks.length; k++) {
          morePanel.appendChild(allLinks[k]);
        }
        overflowWrap.hidden = false;
        setOpen(wasOpen && !prevHidden);
      } else {
        setOpen(false);
        overflowWrap.hidden = true;
      }

      if (activeWasInNav && activeEl) {
        var inClosedPanel = morePanel.hidden && morePanel.contains(activeEl);
        if (inClosedPanel) {
          if (!overflowWrap.hidden) {
            moreBtn.focus({ preventScroll: true });
          }
        } else if (document.activeElement !== activeEl && activeEl.focus) {
          activeEl.focus({ preventScroll: true });
        }
      }
    }

    function scheduleUpdate() {
      if (rafId) {
        return;
      }
      rafId = window.requestAnimationFrame(function () {
        rafId = 0;
        update();
      });
    }

    moreBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      setOpen(morePanel.hidden);
    });

    morePanel.addEventListener('click', function (e) {
      if (e.target && e.target.closest && e.target.closest('a')) {
        setOpen(false);
      }
    });

    document.addEventListener('click', function (e) {
      if (!morePanel.hidden && !overflowWrap.contains(e.target)) {
        setOpen(false);
      }
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !morePanel.hidden) {
        setOpen(false);
        moreBtn.focus();
      }
    });

    overflowWrap.addEventListener('focusout', function (e) {
      if (morePanel.hidden) {
        return;
      }
      var next = e.relatedTarget;
      if (next && !overflowWrap.contains(next)) {
        setOpen(false);
      }
    });

    if (typeof window.ResizeObserver === 'function') {
      var ro = new window.ResizeObserver(scheduleUpdate);
      ro.observe(topbarInner || primaryNav);
    }

    window.addEventListener('resize', scheduleUpdate, { passive: true });
    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') {
      document.fonts.ready.then(scheduleUpdate);
    }

    update();
    return { update: update, scheduleUpdate: scheduleUpdate, setOpen: setOpen };
  }

  function init() {
    collectSections();
    ensureRulerFrost();
    applyTheme(state.theme);
    applyContrast(state.contrast, false);
    buildOdometer();
    buildRulerTape();
    buildRulerLabels();
    applyLanguage(state.lang);

    var contrastBtn = document.getElementById('contrast-toggle');
    if (contrastBtn) {
      contrastBtn.addEventListener('click', function () {
        applyContrast(state.contrast === 'high' ? 'standard' : 'high', true);
      });
    }

    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      });
    }

    var mobileNavBtn = document.getElementById('mobile-nav-toggle');
    var primaryNav = document.getElementById('primary-nav');
    if (mobileNavBtn && primaryNav) {
      var setMobileNav = function (open) {
        primaryNav.classList.toggle('is-open', open);
        mobileNavBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      };
      mobileNavBtn.addEventListener('click', function (e) {
        e.stopPropagation();
        setMobileNav(!primaryNav.classList.contains('is-open'));
      });
      primaryNav.addEventListener('click', function (e) {
        if (e.target && e.target.closest && e.target.closest('a')) {
          setMobileNav(false);
        }
      });
      document.addEventListener('click', function (e) {
        if (primaryNav.classList.contains('is-open') && !primaryNav.contains(e.target) && !mobileNavBtn.contains(e.target)) {
          setMobileNav(false);
        }
      });
      document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && primaryNav.classList.contains('is-open')) {
          setMobileNav(false);
          mobileNavBtn.focus();
        }
      });
      if (window.matchMedia) {
        var desktopNavMq = window.matchMedia('(min-width: 961px)');
        var closeOnDesktop = function (e) {
          if (e.matches && primaryNav.classList.contains('is-open')) {
            setMobileNav(false);
          }
          if (navOverflowController) {
            navOverflowController.update();
          }
        };
        if (desktopNavMq.addEventListener) {
          desktopNavMq.addEventListener('change', closeOnDesktop);
        } else if (desktopNavMq.addListener) {
          desktopNavMq.addListener(closeOnDesktop);
        }
      }
    }

    navOverflowController = initTopbarOverflow(primaryNav);

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn) {
      enBtn.addEventListener('click', function () { applyLanguage('en'); });
    }
    if (zhBtn) {
      zhBtn.addEventListener('click', function () { applyLanguage('zh'); });
    }

    var codeTabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < codeTabs.length; i++) {
      (function (btn, idx) {
        btn.addEventListener('click', function () {
          renderCodeTab(btn.getAttribute('data-tab'));
          updateSectionMarks();
          updateRuler();
        });
        btn.addEventListener('keydown', function (e) {
          var nextIdx = -1;
          if (e.key === 'ArrowRight') {
            nextIdx = (idx + 1) % codeTabs.length;
          } else if (e.key === 'ArrowLeft') {
            nextIdx = (idx - 1 + codeTabs.length) % codeTabs.length;
          } else if (e.key === 'Home') {
            nextIdx = 0;
          } else if (e.key === 'End') {
            nextIdx = codeTabs.length - 1;
          }
          if (nextIdx !== -1) {
            e.preventDefault();
            var nextBtn = codeTabs[nextIdx];
            renderCodeTab(nextBtn.getAttribute('data-tab'));
            nextBtn.focus();
            updateSectionMarks();
            updateRuler();
          }
        });
      })(codeTabs[i], i);
    }

    var copyCodeBtn = document.getElementById('copy-code-btn');
    if (copyCodeBtn) {
      copyCodeBtn.addEventListener('click', function () {
        var snippet = CODE_SNIPPETS[state.tab];
        copyWithFeedback(copyCodeBtn, snippet ? snippet.code : '');
      });
    }

    var copyInstallBtn = document.getElementById('copy-install-btn');
    if (copyInstallBtn) {
      copyInstallBtn.addEventListener('click', function () {
        var cmd = document.getElementById('install-cmd');
        copyWithFeedback(copyInstallBtn, cmd ? cmd.textContent : 'pip install gribx');
      });
    }

    bindRulerEvents();
    updateSectionMarks();
    updateRuler();
    initReveal();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) {
        return;
      }
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
        revealVisibleElements();
        updateRuler();
      });
    }

    window.addEventListener('scroll', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.setAttribute('data-ruler-scrolling', 'on');
        window.clearTimeout(rulerState.scrollIdleTimer);
        rulerState.scrollIdleTimer = window.setTimeout(function () {
          document.documentElement.removeAttribute('data-ruler-scrolling');
        }, 650);
      }
      scheduleUpdate();
    }, { passive: true });
    window.addEventListener('resize', function () {
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });
    window.addEventListener('load', function () {
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });

    if (typeof window.fetch === 'function') {
      window.fetch('docs-manifest.json').then(function (res) {
        return res.ok ? res.json() : null;
      }).then(function (manifest) {
        if (!manifest) return;
        var guideGrid = document.getElementById('guide-grid');
        if (guideGrid && Array.isArray(manifest.guides)) {
          manifest.guides.forEach(function (g, idx) {
            if (guideGrid.querySelector('a[href="' + g.url + '"]')) return;
            var a = document.createElement('a');
            a.className = 'guide-card';
            a.href = g.url;
            a.innerHTML =
              '<div class="guide-card__top hud-label"><span>GUIDE ' + String(idx + 1).padStart(2, '0') + '</span><span>→</span></div>' +
              '<div><div class="guide-card__title">' + escapeHtml(g.title) + '</div></div>';
            guideGrid.appendChild(a);
          });
        }
        var cliChips = document.getElementById('cli-chips');
        if (cliChips && Array.isArray(manifest.cli_commands)) {
          manifest.cli_commands.forEach(function (c) {
            if (cliChips.querySelector('a[href="' + c.url + '"]')) return;
            var a = document.createElement('a');
            a.className = 'cli-chip';
            a.href = c.url;
            a.textContent = c.name;
            cliChips.appendChild(a);
          });
        }
      }).catch(function () {});
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
