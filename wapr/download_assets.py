# Author: Yulin Wang (yulinwang@seu.edu.cn)
# School of Mechanical Engineering, Southeast University, China
# Copyright (c) 2026 Yulin Wang. All rights reserved, except as granted under LICENSE.
# SPDX-License-Identifier: LGPL-2.1-only
# 作者与版权人：Yulin Wang；使用、修改与再分发须遵守项目 LICENSE。
# Third-party portions retain their original notices and terms; see THIRD_PARTY_NOTICES.txt.

# Fetch the four checkpoints and small dataset excerpts from SEU-WYL/WAPR.
# 从 SEU-WYL/WAPR 获取四份权重和各数据集的小样本摘录。
# python -m wapr.download_assets downloads missing packs to the shared resource cache.
# python -m wapr.download_assets 将缺少的数据包下载到共用资源缓存。
# A run that needs one pack calls check_and_fetch_pack(name).
# 某次运行仅需一份时，调用 check_and_fetch_pack(name)。
# Full BOP test sets are not in this repo and are not downloaded here.
# 完整 BOP 测试集不在这个仓库里，此处亦不下载。
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies

# Set transfer defaults before the Hub client reads its configuration.
# 在 Hub 客户端读取配置前设置传输默认值。
if os.path.isfile("/etc/network_turbo"):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
# The public mirror and signed CDN transfers must bypass an academic proxy
# that only forwards GitHub/Hugging Face front-end hosts.
# 公开镜像与签名 CDN 下载绕开只支持 GitHub/Hugging Face 前端域名的学术代理。
proxy_host = urlsplit(getproxies().get("https", "")).hostname
if os.path.isfile("/etc/network_turbo") and proxy_host and proxy_host not in ("localhost", "127.0.0.1", "::1"):
    proxy_bypass = os.environ.get("NO_PROXY", os.environ.get("no_proxy", ""))
    proxy_bypass_hosts = [host.strip() for host in proxy_bypass.split(",") if host.strip()]
    for proxy_bypass_host in ("hf-mirror.com", "cas-bridge.xethub.hf.co", "cas-server.xethub.hf.co", "transfer.xethub.hf.co"):
        if proxy_bypass_host not in proxy_bypass_hosts:
            proxy_bypass_hosts.append(proxy_bypass_host)
    os.environ["NO_PROXY"] = ",".join(proxy_bypass_hosts)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError
from requests.exceptions import ChunkedEncodingError, ConnectionError as HTTPConnectionError, Timeout

from wapr.resources import cache_dir, resource_root, samples_dir, weights_dir

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
RESOURCE_ROOT = Path(resource_root())
WEIGHTS_DIR = Path(weights_dir())
SAMPLES_DIR = Path(samples_dir())

# Model repository; assets/hf/ can supply an optional local resource bundle.
# 模型仓库；assets/hf/ 可提供本地资源包。
repo_id = "SEU-WYL/WAPR"
# Authenticated downloads use the official Hub only.
# 受限资源仅通过官方站点下载。
hub_official = "https://huggingface.co"
# Public third-party models may also use a mirror.
# 第三方公开模型也可使用镜像。
hub_mirror = "https://hf-mirror.com"
repo_type = "model"
weight_names = (
    "wapr_w_mask.pth",
    "wapr_wo_mask.pth",
    "sapr.pth",
    "wbps.pth",
)
# One frame each. pose_lmo is that LM-O frame in meters for examples/02_one_category_one_instance.py.
# 每个数据集一帧。pose_lmo 是同一帧 LM-O，单位已换成米，给 examples/02_one_category_one_instance.py。
sample_names = ("pose_lmo", "lmo", "ycbv", "tless", "tudl")
# These files are all needed by the first pose lesson; meta.json alone does not
# prove that its RGB, depth, mesh, and mask were placed successfully.
# 第一节位姿课会读取全部这些文件；只有 meta.json 不足以证明 RGB、深度、网格和 mask 已放齐。
pose_lmo_required_files = ("meta.json", "rgb.png", "depth.npy", "model.ply", "mask.png")
# The LM-O lessons read both frames, all eight CADs, and the published 2D excerpt.
# LM-O 教程要读两帧、八份 CAD，以及已公布的 2D 检测摘录。
lmo_required_files = (
    "PROVENANCE.txt",
    "cnos-fastsam_scene2_im307.json",
    "models/models_info.json",
    "models/obj_000001.ply",
    "models/obj_000005.ply",
    "models/obj_000006.ply",
    "models/obj_000008.ply",
    "models/obj_000009.ply",
    "models/obj_000010.ply",
    "models/obj_000011.ply",
    "models/obj_000012.ply",
    "test/000002/scene_camera.json",
    "test/000002/rgb/000001.png",
    "test/000002/rgb/000307.png",
    "test/000002/depth/000001.png",
    "test/000002/depth/000307.png",
)
# Check the files a one-frame BOP lesson actually opens, not only its provenance marker.
# 检查单帧 BOP 教程实际读取的文件，而不只检查溯源标记。
bop_required_files = {
    "ycbv": (
        "PROVENANCE.txt", "models/models_info.json", "models/obj_000005.ply",
        "test/000050/scene_camera.json", "test/000050/scene_gt.json",
        "test/000050/rgb/001130.png", "test/000050/depth/001130.png",
    ),
    "tless": (
        "PROVENANCE.txt", "models/models_info.json", "models/obj_000030.ply",
        "test_primesense/000001/scene_camera.json", "test_primesense/000001/scene_gt.json",
        "test_primesense/000001/rgb/000001.png", "test_primesense/000001/depth/000001.png",
    ),
    "tudl": (
        "PROVENANCE.txt", "models/models_info.json", "models/obj_000001.ply",
        "test/000001/scene_camera.json", "test/000001/scene_gt.json",
        "test/000001/rgb/000000.png", "test/000001/depth/000000.png",
    ),
}
# wapr_sapr_wbps is the four pose checkpoints, written under weights_dir():
# wapr_w_mask.pth, wapr_wo_mask.pth, sapr.pth, wbps.pth.
# wapr_sapr_wbps 是四份位姿权重，写到 weights_dir() 返回的目录：
# wapr_w_mask.pth、wapr_wo_mask.pth、sapr.pth、wbps.pth。
pack_names = ("wapr_sapr_wbps",) + sample_names
# Empty downloads every pack above. A tuple downloads those names only.
# 空元组下载上面的每一个示例包。若写入名称，则仅下载所列数据包。
only = ()


def _download_from_hub(download_file, **options):
    """Resume interrupted transfers on the official Hub. / 仅在官方站点续传中断的下载。"""
    for attempt in range(3):
        try:
            return download_file(repo_id=repo_id, endpoint=hub_official, token=True, **options)
        except (ChunkedEncodingError, HTTPConnectionError, Timeout):
            if attempt == 2:
                raise RuntimeError("Download interrupted. Retry to resume. / 下载中断，请重试以续传。") from None
            print("Resuming WAPR download / 正在续传 WAPR 资源", flush=True)
            time.sleep(2 ** attempt)
            continue
        except (LocalTokenNotFoundError, HfHubHTTPError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            gated = isinstance(error, GatedRepoError) or status == 403
            if not gated and not isinstance(error, LocalTokenNotFoundError) and status != 401:
                raise
            detail = str(error).lower()
        url = f"{hub_official}/{repo_id}"
        if gated:
            if "awaiting" in detail or "pending" in detail or "under review" in detail:
                message = "Request pending. Please wait for approval. / 申请正在审核中，请等待批准。"
            elif "rejected" in detail:
                message = "Access request declined. / 申请未获批准。"
            else:
                message = ("Request access and check that your token can read this model. / "
                           "请申请访问并确认令牌有权读取该模型。")
        else:
            message = ("Run hf auth login with the approved account. / "
                       "请用获批账号运行 hf auth login。")
        raise PermissionError(f"{message} {url}") from None


def _fetch_example_sample(name):
    """Fetch only requested tutorial files, verifying their pinned SHA256.

    仅获取明确请求的教程文件，并核验固定 SHA256；不下载完整数据集。
    """
    catalog_path = Path(__file__).with_name("example_assets.json")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if name not in catalog:
        raise KeyError(name)
    spec = catalog[name]
    destination_root = SAMPLES_DIR / spec["folder"]
    for relative, identity in spec["files"].items():
        destination = destination_root / relative
        if destination.is_file() and destination.stat().st_size == identity["bytes"]:
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            if digest == identity["sha256"]:
                continue
        local = ASSETS_DIR / "hf" / "samples" / spec["folder"] / relative
        source = None
        if local.is_file() and local.stat().st_size == identity["bytes"] and hashlib.sha256(local.read_bytes()).hexdigest() == identity["sha256"]:
            source = local
        else:
            source = Path(_download_from_hub(
                hf_hub_download, filename="samples/" + spec["folder"] + "/" + relative,
            ))
            if source.stat().st_size != identity["bytes"] or hashlib.sha256(source.read_bytes()).hexdigest() != identity["sha256"]:
                raise RuntimeError("Tutorial file checksum mismatch / 教程文件校验失败")
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_name(destination.name + ".pending")
        shutil.copy2(source, pending)
        os.replace(pending, destination)
    print("WAPR_SAMPLE_READY", name, str(destination_root), flush=True)
    return str(destination_root)


def _marker(name):
    """
    # Marker path in the shared resource cache; pack_ready checks required files too.

    ## Args

        - name: wapr_sapr_wbps, pose_lmo, or a small BOP pack: lmo, ycbv, tless, tudl. Markers live under cache/weights/ and cache/samples/.

    ## Returns

        - Returns a Path.

    ---

    # 共用资源缓存中的标记路径；pack_ready 还检查实际所需文件。

    ## 参数

        - name: wapr_sapr_wbps、pose_lmo，或 BOP 小样本包：lmo、ycbv、tless、tudl。标记位于 cache/weights/ 与 cache/samples/。

    ## 返回

        - 返回 Path。

"""
    if name == "wapr_sapr_wbps":
        return WEIGHTS_DIR / weight_names[0]
    if name == "pose_lmo":
        return SAMPLES_DIR / "pose_lmo" / "meta.json"
    return SAMPLES_DIR / "bop" / name / "PROVENANCE.txt"


def pack_ready(name):
    """
    # True when the placed files for this pack are on disk.

    ## Args

        - name: _marker. Every pack checks the files needed by its lesson.

    ---

    # 该示例包的目标文件已在磁盘上时返回 True。

    ## 参数

        - name 与 _marker 相同。
        - wapr_sapr_wbps 在 cache/weights/ 下四份位姿权重均存在时视为就绪。
        - pose_lmo 需要第一节课使用的五个文件。
        - lmo 需要两帧、CAD 及已公布的 2D 检测摘录。
        - 其他 BOP 小样也检查相机、RGB、深度和物体网格文件。

"""
    if name == "wapr_sapr_wbps":
        paths = (WEIGHTS_DIR / item for item in weight_names)
        return all(path.is_file() and path.stat().st_size for path in paths)
    if name == "pose_lmo":
        sample_dir = SAMPLES_DIR / "pose_lmo"
        return all((sample_dir / item).is_file() for item in pose_lmo_required_files)
    if name == "lmo":
        sample_dir = SAMPLES_DIR / "bop" / "lmo"
        return all((sample_dir / item).is_file() for item in lmo_required_files)
    if name in bop_required_files:
        sample_dir = SAMPLES_DIR / "bop" / name
        return all((sample_dir / item).is_file() for item in bop_required_files[name])
    return _marker(name).is_file()


def _local_source(name):
    """
    # The same bytes under assets/hf/ when a local resource bundle is available.

    ## Args

        - name: pack_ready. Return a local source only when its required files are present.

    ## Returns

        - Returns paths, a directory, or None.

    ---

    # 如果本机已有 assets/hf/ 本地资源包，则返回其中对应的文件。

    ## 参数

        - name 与 pack_ready 相同。
        - wapr_sapr_wbps 返回四份位姿权重。
        - pose_lmo 五个课件文件齐全时返回源目录；其他 BOP 小样本的来源以溯源标记判断。
        - BOP 小样需要各自的相机、RGB、深度和物体网格文件齐全。

    ## 返回

        - 若不存在则返回 None。

"""
    if name == "wapr_sapr_wbps":
        paths = [ASSETS_DIR / "hf" / item for item in weight_names]
        if all(path.is_file() and path.stat().st_size for path in paths):
            return paths
        return None
    if name == "pose_lmo":
        src = ASSETS_DIR / "hf" / "samples" / "pose_lmo"
        if all((src / item).is_file() for item in pose_lmo_required_files):
            return src
        return None
    if name == "lmo":
        src = ASSETS_DIR / "hf" / "samples" / "bop" / "lmo"
        if all((src / item).is_file() for item in lmo_required_files):
            return src
        return None
    src = ASSETS_DIR / "hf" / "samples" / "bop" / name
    required = bop_required_files.get(name)
    if required is not None and all((src / item).is_file() for item in required):
        return src
    return None


def _place_local(name, source):
    """
    # Copy one local pack into cache/weights/ or cache/samples/. Returns None.

        name selects the destination.

        source is the list or directory from _local_source.

    ---

    # 将一份本地示例包复制到 cache/weights/ 或 cache/samples/。

        name 决定目标位置。

        source 是 _local_source 返回的列表或目录。

    ## 返回

        - 返回 None。

"""
    if name == "wapr_sapr_wbps":
        dest_dir = WEIGHTS_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in source:
            shutil.copy2(src, dest_dir / src.name)
        terms = ASSETS_DIR / "hf" / "WEIGHTS_LICENSE.txt"
        if terms.is_file():
            shutil.copy2(terms, dest_dir / terms.name)
        return
    if name == "pose_lmo":
        dest = SAMPLES_DIR / "pose_lmo"
    else:
        dest = SAMPLES_DIR / "bop" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, dest, dirs_exist_ok=True)


def _patterns(names):
    """
    # Hugging Face allow-patterns for the packs still to fetch.

    ## Args

        - names: an iterable of pack names. wapr_sapr_wbps expands to wapr_w_mask.pth, wapr_wo_mask.pth, sapr.pth, and wbps.pth. pose_lmo uses samples/pose_lmo/**. A BOP sample uses samples/bop/<name>/**.

    ## Returns

        - Returns a list of strings.

    ---

    # 尚待获取的示例包在 Hugging Face 上的匹配模式。

    ## 参数

        - names: 示例包名字。wapr_sapr_wbps 展开成 wapr_w_mask.pth、wapr_wo_mask.pth、sapr.pth、wbps.pth。pose_lmo 用 samples/pose_lmo/**。BOP 小样本用 samples/bop/<name>/**。

    ## 返回

        - 返回字符串列表。

"""
    patterns = []
    for name in names:
        if name == "wapr_sapr_wbps":
            patterns.extend(weight_names)
        elif name == "pose_lmo":
            patterns.append("samples/pose_lmo/**")
        else:
            patterns.append("samples/bop/%s/**" % name)
    return patterns


def _place_download(staging, names):
    """
    # Copy fetched packs from the snapshot into cache/weights/ or cache/samples/. Returns None.

    ## Args

        - staging: the snapshot directory.
        - names: the packs that were fetched. A missing file or directory raises FileNotFoundError.

    ---

    # 将已下载的示例包从快照目录复制到 cache/weights/ 或 cache/samples/。

    ## 参数

        - staging: 快照目录。
        - names: 本次下载的示例包。缺文件或缺目录时抛出 FileNotFoundError。

    ## 返回

        - 返回 None。

"""
    staging = Path(staging)
    if "wapr_sapr_wbps" in names:
        dest_dir = WEIGHTS_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)
        # Check the whole set before replacing any local checkpoint.
        # 先确认整套权重齐全，再更新本地文件。
        for item in weight_names:
            src = staging / item
            if not src.is_file() or not src.stat().st_size:
                raise FileNotFoundError("%s is missing in %s" % (item, repo_id))
        for item in weight_names:
            src = staging / item
            # Staging and destination share a filesystem, so a completed weight
            # can be placed without keeping another large copy.
            # 暂存区与目标目录位于同一文件系统，避免为大权重再保留一份副本。
            os.replace(src, dest_dir / item)
        terms = Path(__file__).with_name("weight_license") / "WEIGHTS_LICENSE.txt"
        shutil.copyfile(terms, staging / terms.name)
        os.replace(staging / terms.name, dest_dir / terms.name)
    for name in names:
        if name == "wapr_sapr_wbps":
            continue
        if name == "pose_lmo":
            src = staging / "samples" / "pose_lmo"
            dest = SAMPLES_DIR / "pose_lmo"
        else:
            src = staging / "samples" / "bop" / name
            dest = SAMPLES_DIR / "bop" / name
        if not src.is_dir():
            raise FileNotFoundError("samples pack %s is missing in %s" % (name, repo_id))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest, dirs_exist_ok=True)


def _fetch_snapshot(staging_dir, names):
    """Download one approved snapshot. / 从获准访问的仓库获取同一版本的文件。"""
    _download_from_hub(
        snapshot_download,
        repo_type=repo_type,
        allow_patterns=_patterns(names),
        local_dir=str(staging_dir),
        etag_timeout=30.0,
        headers={"Accept-Encoding": "identity"},
    )


def download(names):
    """Copy local packs or download them with the user's Hugging Face account.

    优先使用本地资源包，缺失时通过用户的 Hugging Face 账号下载。
    """
    names = tuple(names)
    pending = []
    for name in names:
        if name not in pack_names:
            raise KeyError(name)
        source = _local_source(name)
        if source is not None:
            _place_local(name, source)
            print("copied", name, flush=True)
        else:
            pending.append(name)
    if not pending:
        return
    RESOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    # Stable download staging survives disconnects; files are placed only after
    # the Hub finishes the requested snapshot. Keep the existing resource root.
    # 固定下载暂存目录保留断线续传；Hub 完成请求后再放置文件，不改变现有资源根目录。
    staging_dir = Path(cache_dir()) / "downloads" / "-".join(sorted(pending))
    staging_dir.mkdir(parents=True, exist_ok=True)
    with (staging_dir / ".lock").open("a") as download_lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(download_lock.fileno(), fcntl.LOCK_EX)
        _fetch_snapshot(staging_dir, pending)
        _place_download(staging_dir, pending)
    for name in pending:
        print("downloaded", name, flush=True)


def check_and_fetch_pack(name):
    """
    # Check, then fetch.

        Complete local packs work offline.

        When the check fails, two ways remain. If this machine already has the same files under assets/hf/, copy them into place and do not use the network. Otherwise download this one pack from the Hugging Face model repo SEU-WYL/WAPR, then copy it into place.

        Request access at https://huggingface.co/SEU-WYL/WAPR and run hf auth login after approval.

        A failed check fetches the whole pack again. Files from that pack that were already on disk are overwritten. A passed check never overwrites.

        The full BOP test set is not fetched. Detector weights are not fetched. Any other name raises KeyError.

    ## Args

        - name: which pack. The check and the files are different for each name.
        - wapr_sapr_wbps: the four pose checkpoints in cache/weights/: wapr_w_mask.pth, wapr_wo_mask.pth, sapr.pth, and wbps.pth. These are WAPR with a mask, WAPR without a mask, SAPR, and WBPS. One missing file fetches all four again.
        - pose_lmo: one LM-O frame in meters, for examples/02_one_category_one_instance.py. Required files live under cache/samples/pose_lmo/.
        - lmo, ycbv, tless, tudl: small BOP packs under cache/samples/bop/<name>/, checked with their required files. These are not full test sets.

    ## Returns

        - Returns None.

    ---

    # 先检查本地文件，缺失时再获取。

        本地资源齐全时可离线使用。

        检查未通过时有两种途径。若本机 assets/hf/ 中已有相同文件，则复制到目标位置，不访问网络。否则从 Hugging Face 模型仓库 SEU-WYL/WAPR 下载该数据包，再复制到目标位置。

        请在 https://huggingface.co/SEU-WYL/WAPR 申请访问，获批后运行 hf auth login。

        检查未通过时将重新获取整份数据。该数据包中已在磁盘上的文件将被覆盖。检查通过时不予覆盖。

        不下载完整的 BOP 测试集，也不下载检测器权重。其他名称抛出 KeyError。

    ## 参数

        - name: 所获取的数据包。每个名字检查的文件和写入的位置均不同。
        - wapr_sapr_wbps: cache/weights/ 下四份位姿权重 wapr_w_mask.pth、wapr_wo_mask.pth、sapr.pth、wbps.pth。它们是带 mask 的 WAPR、不带 mask 的 WAPR、SAPR、WBPS。任一文件缺失时，四份均重新获取。
        - pose_lmo: 一帧 LM-O，单位为米，供示例 02 使用；所需文件位于 cache/samples/pose_lmo/。
        - lmo、ycbv、tless、tudl: cache/samples/bop/<名称>/ 下的 BOP 小样，检查实际所需文件，不下载完整测试集。

    ## 返回

        - 返回 None。

"""
    # Optional sequences never join the default core download list.
    # 可选序列不加入默认核心下载清单，只在对应示例请求时获取。
    if name in ("taco", "robi"):
        _fetch_example_sample(name)
        return
    if pack_ready(name):
        return
    print("WAPR_RESOURCES", str(RESOURCE_ROOT), flush=True)
    download((name,))


def main():
    """
    # Download every small pack, or the names in only.

        Packs already on disk stay put.

        Returns None.

        only is the module tuple.

        An empty only means pack_names: wapr_sapr_wbps plus the small sample packs.

        Run it as python -m wapr.download_assets.

        The if __name__ block is the caller.

    ---

    # 下载每一个示例包，或 only 中列出的名称。

        已在磁盘上的示例包保持不变。

        返回 None。

        only 是模块里的元组。

        空元组表示 pack_names，即四份位姿权重和各数据集的小样本包。

        运行方式是 python -m wapr.download_assets。

        由 if __name__ 块调用。
    """
    names = pack_names if len(only) == 0 else only
    print("WAPR_RESOURCES", str(RESOURCE_ROOT), flush=True)
    missing = [name for name in names if not pack_ready(name)]
    if not missing:
        print("present", list(names), flush=True)
        return
    download(missing)


if __name__ == "__main__":
    main()
