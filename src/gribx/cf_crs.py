"""Pure-Python CF-1.8 grid_mapping & WKT2 CRS builder consuming Rust ``GribIndex.grid_spec()``."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ._source import normalize_usable_grid_md5

_CRS_CACHE_MAX = 4096
_CF_CRS_CACHE: dict[tuple[str, tuple[Any, ...]], dict[str, Any] | None] = {}

_DEG_UNIT = 'ANGLEUNIT["degree",0.0174532925199433]'
_DEG_UNIT_EPSG = 'ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]'
_METRE_UNIT = 'LENGTHUNIT["metre",1]'
_METRE_UNIT_EPSG = 'LENGTHUNIT["metre",1,ID["EPSG",9001]]'
_ELLIPSOIDAL_CS = (
    "CS[ellipsoidal,2],"
    f'AXIS["longitude",east,ORDER[1],{_DEG_UNIT_EPSG}],'
    f'AXIS["latitude",north,ORDER[2],{_DEG_UNIT_EPSG}]'
)
_CARTESIAN_CS = (
    "CS[Cartesian,2],"
    f'AXIS["(E)",east,ORDER[1],{_METRE_UNIT_EPSG}],'
    f'AXIS["(N)",north,ORDER[2],{_METRE_UNIT_EPSG}]'
)

_GEOGRAPHIC_GRID_TYPES = frozenset(
    {
        "regular_ll",
        "regular_gg",
        "reduced_gg",
        "reduced_ll",
        "varres_ll",
        "stretched_ll",
        "stretched_gg",
        "reduced_stretched_gg",
    }
)

_ROTATED_GRID_TYPES = frozenset(
    {
        "rotated_ll",
        "rotated_gg",
        "reduced_rotated_gg",
        "varres_rotated_ll",
        "stretched_rotated_ll",
        "stretched_rotated_gg",
        "reduced_stretched_rotated_gg",
    }
)


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _fmt(value: float) -> str:
    return f"{_clean_zero(value):.15g}"


def _wrap_lon_180(lon: float) -> float:
    wrapped = ((float(lon) + 180.0) % 360.0) - 180.0
    if wrapped == -180.0 and lon > 0.0:
        return 180.0
    return _clean_zero(wrapped)


def _earth_params(spec: Mapping[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any], str, float]:
    """Extract CF earth attributes, WKT2 ELLIPSOID clause, and equatorial radius."""
    earth = spec.get("earth")
    if not isinstance(earth, Mapping):
        earth = {}
    is_oblate = bool(earth.get("is_oblate", False))
    radius_m = earth.get("radius_m")
    if radius_m is None:
        radius_m = spec.get("earth_radius_m")
    major_m = earth.get("major_axis_m")
    minor_m = earth.get("minor_axis_m")
    earth_tuple = (is_oblate, radius_m, major_m, minor_m)

    if is_oblate and major_m is not None and minor_m is not None:
        a = float(major_m)
        b = float(minor_m)
        if a > 0.0 and b > 0.0 and abs(a - b) >= 1e-12:
            inv_f = a / (a - b)
            attrs: dict[str, Any] = {
                "semi_major_axis": a,
                "semi_minor_axis": b,
            }
            ellipsoid = f'ELLIPSOID["undefined",{_fmt(a)},{_fmt(inv_f)},{_METRE_UNIT_EPSG}]'
            return earth_tuple, attrs, ellipsoid, a
        r = a if a > 0.0 else 6_378_137.0
    else:
        r = float(radius_m) if radius_m is not None else 6_371_229.0

    attrs = {"earth_radius": r}
    ellipsoid = f'ELLIPSOID["undefined",{_fmt(r)},0,{_METRE_UNIT_EPSG}]'
    return earth_tuple, attrs, ellipsoid, r


def _base_geog_crs(ellipsoid: str, *, name: str = "undefined") -> str:
    return (
        f'BASEGEOGCRS["{name}",DATUM["{name}",{ellipsoid}],PRIMEM["Greenwich",0,{_DEG_UNIT},ID["EPSG",8901]]]'
    )


def _proj_crs(base_geog: str, method: str, params_wkt: list[str], *, name: str = "undefined") -> str:
    body = ",".join([f"METHOD[{method}]", *params_wkt])
    return f'PROJCRS["{name}",{base_geog},CONVERSION["unknown",{body}],{_CARTESIAN_CS}]'


def _deg_param(label: str, val: float, epsg: int | None = None, *, epsg_unit: bool = False) -> str:
    unit = _DEG_UNIT_EPSG if epsg_unit else _DEG_UNIT
    if epsg is None:
        return f'PARAMETER["{label}",{_fmt(val)},{unit}]'
    return f'PARAMETER["{label}",{_fmt(val)},{unit},ID["EPSG",{epsg}]]'


def _len_param(label: str, val: float, epsg: int | None = None) -> str:
    if epsg is None:
        return f'PARAMETER["{label}",{_fmt(val)},{_METRE_UNIT}]'
    return f'PARAMETER["{label}",{_fmt(val)},{_METRE_UNIT},ID["EPSG",{epsg}]]'


def _scale_param(label: str, val: float, epsg: int) -> str:
    return f'PARAMETER["{label}",{_fmt(val)},SCALEUNIT["unity",1],ID["EPSG",{epsg}]]'


def _rotated_pole_cf_and_wkt(
    np_lat: float,
    np_lon: float,
    np_grid_lon: float,
    earth_attrs: dict[str, Any],
    base_geog: str,
) -> tuple[dict[str, Any], str]:
    cf_attrs: dict[str, Any] = {
        "grid_mapping_name": "rotated_latitude_longitude",
        "grid_north_pole_latitude": np_lat,
        "grid_north_pole_longitude": np_lon,
        "north_pole_grid_longitude": np_grid_lon,
        **earth_attrs,
    }
    wkt = (
        f'GEOGCRS["undefined",{base_geog},'
        'DERIVINGCONVERSION["Pole rotation (netCDF CF convention)",'
        'METHOD["Pole rotation (netCDF CF convention)"],'
        f"{_deg_param('Grid north pole latitude (netCDF CF convention)', np_lat, epsg_unit=True)},"
        f"{_deg_param('Grid north pole longitude (netCDF CF convention)', np_lon, epsg_unit=True)},"
        f"{_deg_param('North pole grid longitude (netCDF CF convention)', np_grid_lon, epsg_unit=True)}],"
        f"{_ELLIPSOIDAL_CS}]"
    )
    return cf_attrs, wkt


def _build_cf_attrs_and_wkt(
    spec: Mapping[str, Any],
    earth_attrs: dict[str, Any],
    ellipsoid: str,
    r_eq: float,
) -> dict[str, Any] | None:
    grid_type = str(spec.get("grid_type") or spec.get("projection") or spec.get("family") or "")
    base_geog = _base_geog_crs(ellipsoid)

    if grid_type in _GEOGRAPHIC_GRID_TYPES:
        cf_attrs: dict[str, Any] = {
            "grid_mapping_name": "latitude_longitude",
            "longitude_of_prime_meridian": 0.0,
            **earth_attrs,
        }
        if grid_type == "reduced_gg":
            cf_attrs["grid_type"] = "reduced_gg"
            pl_raw = spec.get("pl")
            if pl_raw is not None:
                cf_attrs["pl"] = [int(v) for v in pl_raw]
            n_raw = spec.get("N")
            if n_raw is not None:
                cf_attrs["N"] = int(n_raw)
            for key in ("lat_first", "lat_last", "lon_first", "lon_last"):
                val = spec.get(key)
                if val is not None:
                    cf_attrs[key] = _clean_zero(float(val))
        wkt = (
            f'GEOGCRS["undefined",DATUM["undefined",{ellipsoid}],'
            f'PRIMEM["Greenwich",0,{_DEG_UNIT},ID["EPSG",8901]],{_ELLIPSOIDAL_CS}]'
        )
    elif grid_type in _ROTATED_GRID_TYPES:
        sp_lat = float(spec["lat_south_pole"]) if spec.get("lat_south_pole") is not None else -90.0
        sp_lon = float(spec["lon_south_pole"]) if spec.get("lon_south_pole") is not None else 0.0
        rot_angle = float(spec["angle_of_rotation"]) if spec.get("angle_of_rotation") is not None else 0.0
        np_lat = _clean_zero(-sp_lat)
        # ecCodes `unrotate` / grid.rs subtract angle_of_rotation from output geographic longitude,
        # which in CF Pole rotation (o_lon_p=0) shifts grid_north_pole_longitude by -rot_angle.
        np_lon = _wrap_lon_180(sp_lon - rot_angle + 180.0)
        cf_attrs, wkt = _rotated_pole_cf_and_wkt(np_lat, np_lon, 0.0, earth_attrs, base_geog)
    elif grid_type == "ncep_32769":
        centre_lat_raw = spec.get("centreLatitudeInDegrees")
        if centre_lat_raw is None:
            centre_lat_raw = spec.get("lat_last")
        centre_lon_raw = spec.get("centreLongitudeInDegrees")
        if centre_lon_raw is None:
            centre_lon_raw = spec.get("lon_last")
        centre_lat = float(centre_lat_raw) if centre_lat_raw is not None else 0.0
        centre_lon = float(centre_lon_raw) if centre_lon_raw is not None else 0.0
        if centre_lat >= 0.0:
            np_lat = _clean_zero(90.0 - centre_lat)
            np_lon = _wrap_lon_180(centre_lon + 180.0)
            np_grid_lon = 0.0
        else:
            np_lat = _clean_zero(90.0 + centre_lat)
            np_lon = _wrap_lon_180(centre_lon)
            np_grid_lon = 180.0
        cf_attrs, wkt = _rotated_pole_cf_and_wkt(np_lat, np_lon, np_grid_lon, earth_attrs, base_geog)
    elif grid_type in ("lambert", "lambert_lam", "oblique_lambert", "lambert_bf"):
        latin1 = float(spec["latin1"]) if spec.get("latin1") is not None else float(spec.get("lad") or 0.0)
        latin2_raw = spec.get("latin2")
        latin2 = float(latin2_raw) if latin2_raw is not None else latin1
        lat0 = float(spec["lad"]) if spec.get("lad") is not None else latin1
        lon0 = _clean_zero(float(spec["lov"]) if spec.get("lov") is not None else 0.0)
        is_1sp = latin2_raw is None or (abs(latin1 - latin2) < 1e-12 and abs(lat0 - latin1) < 1e-12)
        std_par: float | list[float] = (
            _clean_zero(latin1) if is_1sp else [_clean_zero(latin1), _clean_zero(latin2)]
        )
        cf_attrs = {
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": std_par,
            "longitude_of_central_meridian": lon0,
            "latitude_of_projection_origin": _clean_zero(lat0),
            "false_easting": 0.0,
            "false_northing": 0.0,
            **earth_attrs,
        }
        if is_1sp:
            wkt = _proj_crs(
                base_geog,
                '"Lambert Conic Conformal (1SP)",ID["EPSG",9801]',
                [
                    _deg_param("Latitude of natural origin", lat0, 8801),
                    _deg_param("Longitude of natural origin", lon0, 8802),
                    _scale_param("Scale factor at natural origin", 1.0, 8805),
                    _len_param("False easting", 0.0, 8806),
                    _len_param("False northing", 0.0, 8807),
                ],
            )
        else:
            wkt = _proj_crs(
                base_geog,
                '"Lambert Conic Conformal (2SP)",ID["EPSG",9802]',
                [
                    _deg_param("Latitude of 1st standard parallel", latin1, 8823),
                    _deg_param("Latitude of 2nd standard parallel", latin2, 8824),
                    _deg_param("Latitude of false origin", lat0, 8821),
                    _deg_param("Longitude of false origin", lon0, 8822),
                    _len_param("Easting at false origin", 0.0, 8826),
                    _len_param("Northing at false origin", 0.0, 8827),
                ],
            )
    elif grid_type in ("polar_stereographic", "polar_stereographic_lam", "polar_stereographic_bf"):
        south_pole = bool(spec.get("south_pole_on_plane", False))
        lat0 = -90.0 if south_pole else 90.0
        lov = _clean_zero(float(spec["lov"]) if spec.get("lov") is not None else 0.0)
        lad_raw = float(spec["lad"]) if spec.get("lad") is not None else 60.0
        # Polar Stereographic Variant B (EPSG:9829) determines hemisphere from the sign of standard_parallel.
        std_par_ps = _clean_zero(-abs(lad_raw) if south_pole else abs(lad_raw))
        cf_attrs = {
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": lov,
            "standard_parallel": std_par_ps,
            "latitude_of_projection_origin": lat0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            **earth_attrs,
        }
        wkt = _proj_crs(
            base_geog,
            '"Polar Stereographic (variant B)",ID["EPSG",9829]',
            [
                _deg_param("Latitude of standard parallel", std_par_ps, 8832),
                _deg_param("Longitude of origin", lov, 8833),
                _len_param("False easting", 0.0, 8806),
                _len_param("False northing", 0.0, 8807),
            ],
        )
    elif grid_type in ("mercator", "mercator_lam", "mercator_bf"):
        std_par_m = _clean_zero(float(spec["lad"]) if spec.get("lad") is not None else 0.0)
        lon0_val = spec.get("orientation_of_grid")
        if lon0_val is None:
            lon0_val = spec.get("lov")
        lon0 = _clean_zero(float(lon0_val) if lon0_val is not None else 0.0)
        cf_attrs = {
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": lon0,
            "standard_parallel": std_par_m,
            "false_easting": 0.0,
            "false_northing": 0.0,
            **earth_attrs,
        }
        wkt = _proj_crs(
            base_geog,
            '"Mercator (variant B)",ID["EPSG",9805]',
            [
                _deg_param("Latitude of 1st standard parallel", std_par_m, 8823),
                _deg_param("Longitude of natural origin", lon0, 8802),
                _len_param("False easting", 0.0, 8806),
                _len_param("False northing", 0.0, 8807),
            ],
        )
    elif grid_type == "lambert_azimuthal_equal_area":
        lat0_val = spec.get("standard_parallel")
        if lat0_val is None:
            lat0_val = spec.get("lad")
        lon0_val = spec.get("central_longitude")
        if lon0_val is None:
            lon0_val = spec.get("lov")
        lat0 = _clean_zero(float(lat0_val) if lat0_val is not None else 0.0)
        lon0 = _clean_zero(float(lon0_val) if lon0_val is not None else 0.0)
        cf_attrs = {
            "grid_mapping_name": "lambert_azimuthal_equal_area",
            "latitude_of_projection_origin": lat0,
            "longitude_of_projection_origin": lon0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            **earth_attrs,
        }
        wkt = _proj_crs(
            base_geog,
            '"Lambert Azimuthal Equal Area",ID["EPSG",9820]',
            [
                _deg_param("Latitude of natural origin", lat0, 8801),
                _deg_param("Longitude of natural origin", lon0, 8802),
                _len_param("False easting", 0.0, 8806),
                _len_param("False northing", 0.0, 8807),
            ],
        )
    elif grid_type == "albers":
        latin1 = _clean_zero(float(spec["latin1"]) if spec.get("latin1") is not None else 0.0)
        latin2 = _clean_zero(float(spec["latin2"]) if spec.get("latin2") is not None else latin1)
        lat0 = _clean_zero(float(spec["lad"]) if spec.get("lad") is not None else latin1)
        lon0 = _clean_zero(float(spec["lov"]) if spec.get("lov") is not None else 0.0)
        cf_attrs = {
            "grid_mapping_name": "albers_conical_equal_area",
            "standard_parallel": [latin1, latin2],
            "longitude_of_central_meridian": lon0,
            "latitude_of_projection_origin": lat0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            **earth_attrs,
        }
        wkt = _proj_crs(
            base_geog,
            '"Albers Equal Area",ID["EPSG",9822]',
            [
                _deg_param("Latitude of false origin", lat0, 8821),
                _deg_param("Longitude of false origin", lon0, 8822),
                _deg_param("Latitude of 1st standard parallel", latin1, 8823),
                _deg_param("Latitude of 2nd standard parallel", latin2, 8824),
                _len_param("Easting at false origin", 0.0, 8826),
                _len_param("Northing at false origin", 0.0, 8827),
            ],
        )
    elif grid_type == "transverse_mercator":
        lat0 = _clean_zero(float(spec["lat0"]) if spec.get("lat0") is not None else 0.0)
        lon0 = _clean_zero(float(spec["lon0"]) if spec.get("lon0") is not None else 0.0)
        scale_k = float(spec["scale_factor"]) if spec.get("scale_factor") is not None else 1.0
        fe = _clean_zero(float(spec["false_easting"]) if spec.get("false_easting") is not None else 0.0)
        fn = _clean_zero(float(spec["false_northing"]) if spec.get("false_northing") is not None else 0.0)
        cf_attrs = {
            "grid_mapping_name": "transverse_mercator",
            "scale_factor_at_central_meridian": scale_k,
            "latitude_of_projection_origin": lat0,
            "longitude_of_central_meridian": lon0,
            "false_easting": fe,
            "false_northing": fn,
            **earth_attrs,
        }
        wkt = _proj_crs(
            base_geog,
            '"Transverse Mercator",ID["EPSG",9807]',
            [
                _deg_param("Latitude of natural origin", lat0, 8801),
                _deg_param("Longitude of natural origin", lon0, 8802),
                _scale_param("Scale factor at natural origin", scale_k, 8805),
                _len_param("False easting", fe, 8806),
                _len_param("False northing", fn, 8807),
            ],
        )
    elif grid_type == "space_view":
        lap = _clean_zero(
            float(spec["lap"]) if spec.get("lap") is not None else float(spec.get("lat_first") or 0.0)
        )
        lop = _clean_zero(
            float(spec["lop"]) if spec.get("lop") is not None else float(spec.get("lon_first") or 0.0)
        )
        nr_raw = spec.get("nr")
        nr = float(nr_raw) if nr_raw is not None else float("inf")
        if math.isfinite(nr) and nr > 1.0:
            height_m = (nr - 1.0) * r_eq
            if abs(lap) < 1e-12:
                cf_attrs = {
                    "grid_mapping_name": "geostationary",
                    "latitude_of_projection_origin": 0.0,
                    "longitude_of_projection_origin": lop,
                    "perspective_point_height": height_m,
                    "sweep_angle_axis": "y",
                    "false_easting": 0.0,
                    "false_northing": 0.0,
                    **earth_attrs,
                }
                wkt = _proj_crs(
                    base_geog,
                    '"Geostationary Satellite (Sweep Y)"',
                    [
                        _len_param("Satellite height", height_m),
                        _deg_param("Latitude of natural origin", 0.0, 8801),
                        _deg_param("Longitude of natural origin", lop, 8802),
                        _len_param("False easting", 0.0, 8806),
                        _len_param("False northing", 0.0, 8807),
                    ],
                )
            else:
                cf_attrs = {
                    "grid_mapping_name": "vertical_perspective",
                    "latitude_of_projection_origin": lap,
                    "longitude_of_projection_origin": lop,
                    "perspective_point_height": height_m,
                    "false_easting": 0.0,
                    "false_northing": 0.0,
                    **earth_attrs,
                }
                wkt = _proj_crs(
                    base_geog,
                    '"Vertical Perspective",ID["EPSG",9838]',
                    [
                        _deg_param("Latitude of topocentric origin", lap, 8834),
                        _deg_param("Longitude of topocentric origin", lop, 8835),
                        _len_param("Ellipsoidal height of topocentric origin", 0.0, 8836),
                        _len_param("Viewpoint height", height_m, 8840),
                    ],
                )
        else:
            cf_attrs = {
                "grid_mapping_name": "orthographic",
                "latitude_of_projection_origin": lap,
                "longitude_of_projection_origin": lop,
                "false_easting": 0.0,
                "false_northing": 0.0,
                **earth_attrs,
            }
            wkt = _proj_crs(
                base_geog,
                '"Orthographic",ID["EPSG",9840]',
                [
                    _deg_param("Latitude of natural origin", lap, 8801),
                    _deg_param("Longitude of natural origin", lop, 8802),
                    _len_param("False easting", 0.0, 8806),
                    _len_param("False northing", 0.0, 8807),
                ],
            )
    elif grid_type == "equatorial_azimuthal_equidistant":
        lat0_val = spec.get("lat_tangency")
        if lat0_val is None:
            lat0_val = spec.get("lat_first")
        lon0_val = spec.get("lon_tangency")
        if lon0_val is None:
            lon0_val = spec.get("lon_first")
        lat0 = _clean_zero(float(lat0_val) if lat0_val is not None else 0.0)
        lon0 = _clean_zero(float(lon0_val) if lon0_val is not None else 0.0)
        cf_attrs = {
            "grid_mapping_name": "azimuthal_equidistant",
            "latitude_of_projection_origin": lat0,
            "longitude_of_projection_origin": lon0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            **earth_attrs,
        }
        wkt = _proj_crs(
            base_geog,
            '"Modified Azimuthal Equidistant",ID["EPSG",9832]',
            [
                _deg_param("Latitude of natural origin", lat0, 8801),
                _deg_param("Longitude of natural origin", lon0, 8802),
                _len_param("False easting", 0.0, 8806),
                _len_param("False northing", 0.0, 8807),
            ],
        )
    elif grid_type == "healpix":
        nside = int(spec["nside"]) if spec.get("nside") is not None else 1
        ordering = str(spec.get("ordering") or "ring")
        lon_first = float(spec["lon_first"]) if spec.get("lon_first") is not None else 45.0
        lon0 = _clean_zero(lon_first - 45.0)
        cf_attrs = {
            "grid_mapping_name": "healpix",
            "healpix_nside": nside,
            "indexing_scheme": ordering,
            **earth_attrs,
        }
        if nside > 0 and (nside & (nside - 1)) == 0:
            cf_attrs["refinement_level"] = int(nside.bit_length() - 1)
        hp_base = _base_geog_crs(ellipsoid, name="unknown")
        wkt = _proj_crs(
            hp_base,
            '"PROJ healpix"',
            [_deg_param("lon_0", lon0, epsg_unit=True)],
            name="unknown",
        )
    else:
        return None

    cf_attrs["crs_wkt"] = wkt
    cf_attrs["spatial_ref"] = wkt
    return cf_attrs


def _clone_crs_attrs(attrs: dict[str, Any] | None) -> dict[str, Any] | None:
    if attrs is None:
        return None
    out = dict(attrs)
    if isinstance(out.get("pl"), list):
        out["pl"] = list(out["pl"])
    return out


def cf_crs_from_grid_spec(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build CF-1.8 grid_mapping attributes (including WKT2) from ``GribIndex.grid_spec()``.

    Results are cached by ``(md5_grid_section, earth_tuple)`` for O(1) reuse across
    datasets and variables. Returns ``None`` for non-projected/unsupported grid types.
    """
    earth_tuple, earth_attrs, ellipsoid, r_eq = _earth_params(spec)
    md5 = normalize_usable_grid_md5(spec.get("md5_grid_section"))
    cache_key: tuple[str, tuple[Any, ...]] | None = None
    if md5 is not None:
        cache_key = (md5, earth_tuple)
        cached = _CF_CRS_CACHE.get(cache_key)
        if cached is not None or cache_key in _CF_CRS_CACHE:
            return _clone_crs_attrs(cached)

    result = _build_cf_attrs_and_wkt(spec, earth_attrs, ellipsoid, r_eq)
    if cache_key is not None:
        if len(_CF_CRS_CACHE) >= _CRS_CACHE_MAX:
            _CF_CRS_CACHE.clear()
        _CF_CRS_CACHE[cache_key] = result
    return _clone_crs_attrs(result)


def _first_valid_msg_idx(arr: Any) -> int | None:
    field_id_index = getattr(arr, "field_id_index", None)
    if not isinstance(field_id_index, Mapping):
        return None
    for msg_ids in field_id_index.values():
        for mid in msg_ids:
            if mid >= 0:
                return int(mid)
    return None


def _next_crs_name(existing_names: set[str], count: int) -> str:
    if count == 0 and "crs" not in existing_names:
        return "crs"
    idx = max(1, count)
    while True:
        candidate = f"crs_{idx}"
        if candidate not in existing_names:
            return candidate
        idx += 1


def resolve_dataset_crs_mapping(
    ds: Any,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Resolve O(1)-per-grid ``grid_mapping`` variable assignments for a ``hypercube.Dataset``.

    Returns ``(var_to_crs_name, crs_name_to_attrs)``.
    """
    var_to_crs: dict[str, str] = {}
    crs_vars: dict[str, dict[str, Any]] = {}
    grid_key_to_crs_name: dict[tuple[Any, ...], str] = {}
    md5_to_crs_name: dict[str, str] = {}
    existing_names = set(ds.variables.keys())

    for var_name, var in ds.variables.items():
        arr = getattr(var, "data", None)
        msg_idx = _first_valid_msg_idx(arr)
        if msg_idx is None:
            continue

        metas = getattr(arr, "metas", None)
        md5_hint: str | None = None
        if isinstance(metas, list) and 0 <= msg_idx < len(metas):
            md5_hint = normalize_usable_grid_md5(metas[msg_idx].get("md5GridSection"))

        if md5_hint is not None and md5_hint in md5_to_crs_name:
            mapped_name = md5_to_crs_name[md5_hint]
            if mapped_name:
                var_to_crs[var_name] = mapped_name
            continue

        index = getattr(arr, "index", None)
        if index is None:
            continue
        spec = index.grid_spec(msg_idx)
        crs_attrs = cf_crs_from_grid_spec(spec)
        if crs_attrs is None:
            if md5_hint is not None:
                md5_to_crs_name[md5_hint] = ""
            continue

        earth_tuple, _, _, _ = _earth_params(spec)
        md5_val = normalize_usable_grid_md5(spec.get("md5_grid_section")) or md5_hint
        if md5_val is not None:
            ds_grid_key: tuple[Any, ...] = (md5_val, earth_tuple)
        else:
            pl_key = tuple(crs_attrs["pl"]) if isinstance(crs_attrs.get("pl"), list) else None
            ds_grid_key = (
                crs_attrs.get("grid_mapping_name"),
                crs_attrs.get("crs_wkt"),
                crs_attrs.get("grid_type"),
                pl_key,
            )

        crs_name = grid_key_to_crs_name.get(ds_grid_key)
        if crs_name is None:
            crs_name = _next_crs_name(existing_names, len(crs_vars))
            existing_names.add(crs_name)
            grid_key_to_crs_name[ds_grid_key] = crs_name
            crs_vars[crs_name] = crs_attrs
        if md5_hint is not None:
            md5_to_crs_name[md5_hint] = crs_name
        var_to_crs[var_name] = crs_name

    return var_to_crs, crs_vars


__all__ = [
    "cf_crs_from_grid_spec",
    "resolve_dataset_crs_mapping",
]
