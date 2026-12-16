"""One delivery family per chip, without aliasing physical compilation targets."""

import json
import os
from pathlib import Path

from .runtime.hardware import current_hardware
from .runtime import SchemaError
from .runtime.targets import canonical_soc_model


FAMILIES = {"a2": ("Ascend910B",), "a3": ("Ascend910C",), "a5": ("Ascend950",)}
DISTRIBUTIONS = {"a2": "flashinfer_ascend_a2", "a3": "flashinfer_ascend_a3", "a5": "flashinfer_ascend_a5"}


def canonical_target(value):
    """Return the delivery family, never a replacement runtime SoC."""
    key = value.strip().lower()
    if key in FAMILIES:
        return key
    soc = canonical_soc_model(value.strip())
    return next(name for name, socs in FAMILIES.items() if soc in socs)


def family_socs(value):
    return FAMILIES[canonical_target(value)]


def selected_families(values):
    """Reject repeated chip selections; every chip is released on its own."""
    targets = tuple(canonical_target(value) for value in values)
    if len(set(targets)) != len(targets):
        raise ValueError("duplicate chip targets")
    return targets


def distribution_name(target):
    return DISTRIBUTIONS[canonical_target(target)]


#: Lowest tag worth emitting: aarch64 has no glibc older than this.
MANYLINUX_FLOOR = (2, 17)


def platform_tag(roots, default):
    """Name the glibc the built payload actually needs, instead of staying silent.

    A plain ``linux_<arch>`` tag states no requirement, so pip installs the wheel
    on any Linux and the mismatch only surfaces when the loader fails. Reading
    the requirement back out of the binaries keeps the tag true to whatever
    machine built them: a build host with an older glibc lowers the tag on its
    own, and no one has to remember to edit it.
    """
    from .jit._elf import elf_glibc_requirement

    if not default.startswith("linux_"):
        return default
    highest = None
    found = ()
    for root in roots:
        found = sorted(Path(root).rglob("*.so")) if root and Path(root).is_dir() else ()
        if found:
            break
    if not found:
        raise SchemaError("release wheel carries no host ELF; refusing to guess a platform tag")
    for path in found:
        try:
            version = elf_glibc_requirement(path.read_bytes())
        except SchemaError:
            continue  # Device images and stubs are not host ELFs.
        if version is not None:
            highest = version if highest is None else max(highest, version)
    return "manylinux_%d_%d_%s" % (*max(highest or MANYLINUX_FLOOR, MANYLINUX_FLOOR), default[len("linux_") :])


def prebuilt_packages(directory):
    root = Path(directory).resolve(strict=True)
    paths = (
        (root,)
        if (root / "manifest.json").is_file()
        else tuple(p for p in sorted(root.iterdir()) if p.is_dir() and (p / "manifest.json").is_file())
    )
    if not paths:
        raise ValueError("FLASHINFER_AOT_PREBUILT contains no verified op-package releases")
    return paths


def wheel_target():
    requested = os.environ.get("FLASHINFER_AOT_SOCS", "")
    if requested:
        targets = selected_families(requested.split(","))
        if len(targets) != 1:
            raise ValueError("one wheel requires one chip; build separate a2, a3 and a5 release wheels")
        return targets[0]
    prebuilt = os.environ.get("FLASHINFER_AOT_PREBUILT")
    if prebuilt:
        targets = {
            canonical_target(json.loads((p / "manifest.json").read_text())["spec"]["target_soc"])
            for p in prebuilt_packages(prebuilt)
        }
        if len(targets) != 1:
            raise ValueError("PREBUILT wheel requires one chip; select a2, a3 or a5 explicitly")
        return targets.pop()
    hardware = current_hardware()
    try:
        return canonical_target(hardware.soc_model)
    except ValueError as error:
        raise RuntimeError(
            "cannot detect a supported local NPU; set FLASHINFER_AOT_SOCS="
            "Ascend910B, Ascend910C or Ascend950 for an explicit release build"
        ) from error


def production_kernel_ids(target):
    from .operators.implementation import implementations

    socs = family_socs(target)
    result = tuple(d.kernel_id for d in implementations(backend="ascendc") if d.native.target_soc in socs)
    if not result:
        raise SchemaError("no production Ascend C implementation for wheel target " + target)
    return result


def restore_prebuilt_specs(package, releases):
    """Bind verified exports to current author declarations without an SDK.

    A fresh checkout has generated declarations but no frozen environment.
    PREBUILT takes that environment/spec from each verified release, rather
    than depending on an earlier local compile or freezing on the packager.
    """
    from .jit.cache import verify_build_directory
    from .jit.core import JitSpec
    from .jit.op_package import verify_op_package
    from .jit.recipe import load_build_recipes
    from .runtime.manifest import load_kernel_manifest

    data = Path(package) / "data"
    descriptors = {d.kernel_id: d for d in load_kernel_manifest(data / "kernels/registry.json")}
    authored = {r.kernel_id: r for p in (data / "build/csrc/recipes").glob("*.json") for r in load_build_recipes(p)}
    records = []
    seen = set()
    for release in releases:
        release = Path(release)
        verify_build_directory(release)
        spec = JitSpec.from_dict(json.loads((release / "manifest.json").read_text())["spec"])
        _, recipe = verify_op_package(release, spec)
        descriptor = descriptors.get(spec.kernel_id)
        if (
            descriptor is None
            or spec.kernel_id in seen
            or authored.get(spec.kernel_id) != recipe
            or dict(spec.input_fingerprints).get("kernel") != descriptor.fingerprint
        ):
            raise SchemaError("PREBUILT does not match the current operator declaration: " + spec.kernel_id)
        recipe.validate_descriptor(descriptor)
        spec.validate_descriptor(descriptor)
        seen.add(spec.kernel_id)
        records.append(dict(kernel_id=spec.kernel_id, recipe=recipe.to_dict(), spec=spec.to_dict()))
    if not records:
        raise SchemaError("PREBUILT contains no matching native declarations")
    (data / "kernels/ascendc_specs.json").write_text(
        json.dumps(dict(schema_version=1, kernels=records), indent=2) + "\n"
    )


def finalize_resources(package, *, target, kernel_ids):
    """Keep the installed native catalogs exactly equal to the shipped kernels."""
    target = canonical_target(target)
    selected = set(kernel_ids)
    if not selected or len(selected) != len(kernel_ids):
        raise ValueError("wheel requires a nonempty, unique kernel inventory")
    data = Path(package) / "data"
    # A wheel must carry its own chip's counterpart of every selected recipe
    # variant, so a release built for one chip cannot be published as another.
    recipe_files = tuple((data / "build/csrc/recipes").glob("*.json"))
    authored = [r for path in recipe_files for r in json.loads(path.read_text())]

    def variant_key(record):
        return (record.get("recipe_id", record["kernel_id"]), record.get("implementation"))

    groups = {variant_key(r) for r in authored if r["kernel_id"] in selected}
    required = {r["kernel_id"] for r in authored if variant_key(r) in groups and r["target_soc"] in family_socs(target)}
    if required != selected:
        raise ValueError("wheel family is missing authored recipe variants: " + ", ".join(sorted(required - selected)))
    catalogs = (
        (data / "kernels/registry.json", "kernels", "kernel_id"),
        (data / "kernels/ascendc_specs.json", "kernels", "kernel_id"),
    )
    prepared = []
    for path, key, identity in catalogs:
        payload = json.loads(path.read_text())
        records = [r for r in payload[key] if r[identity] in selected]
        if {r[identity] for r in records} != selected:
            raise ValueError("wheel catalog is incomplete: " + str(path))
        for record in records:
            soc = record.get("target_soc", record.get("recipe", {}).get("target_soc"))
            if canonical_target(soc) != target:
                raise ValueError("wheel catalog contains a different chip target")
        payload[key] = records
        prepared.append((path, payload))
    path = data / "implementations.json"
    payload = json.loads(path.read_text())
    payload["implementations"] = [
        r for r in payload["implementations"] if r["backend"] != "ascendc" or r["kernel_id"] in selected
    ]
    if {r["kernel_id"] for r in payload["implementations"] if r["backend"] == "ascendc"} != selected:
        raise ValueError("wheel implementation catalog does not match its frozen native inventory")
    prepared.append((path, payload))
    for path, payload in prepared:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    for path in recipe_files:
        records = [r for r in json.loads(path.read_text()) if r["kernel_id"] in selected]
        if records:
            path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
        else:
            path.unlink()
    (data / "wheel.json").write_text(
        json.dumps(
            dict(
                schema_version=2,
                family=target,
                soc_models=family_socs(target),
                distribution=distribution_name(target),
                kernel_ids=sorted(selected),
            ),
            indent=2,
        )
        + "\n"
    )
