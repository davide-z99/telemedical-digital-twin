import json
import logging
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema
from pathlib import Path
from typing import Any

logger = logging.getLogger("Validator")

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"

# Dynamic builder from JSON

def _build_schema_from_json(schema_path: Path) -> DataFrameSchema:
    """
    Builds a Pandera DataFrameSchema from a JSON file.
    Supports: type coercion, nullable, strict mode, checks_in_range,
    greater_than, str_matches.
    """
    with open(schema_path, "r", encoding="utf-8") as f:
        content = f.read()
    schema_def = json.loads(content)

    columns = {}
    for col_name, col_def in schema_def["columns"].items():
        dtype = _resolve_dtype(col_def["type"])
        checks = _build_checks(col_def.get("checks", {}))
        columns[col_name] = Column(
            dtype=dtype,
            checks=checks if checks else None,
            nullable=col_def.get("nullable", False)
        )

    return DataFrameSchema(
        columns=columns,
        strict=schema_def.get("strict", False),
        coerce=schema_def.get("coerce", True),
    )


def _resolve_dtype(type_str: str):
    mapping = {
        "int": int,
        "float": float,
        "str": str,
        "bool": bool
    }
    return mapping.get(type_str, str)


def _build_checks(checks_def: dict) -> list[Check]:
    """
    Converts checks defined in JSON into Pandera Check objects.
    """
    checks = []

    if "in_range" in checks_def:
        r = checks_def["in_range"]
        checks.append(
            Check.in_range(
                min_value=r["min_val"],
                max_value=r["max_val"]
            )
        )
    
    if "greater_than" in checks_def:
        checks.append(Check.greater_than(checks_def["greater_than"]))
    
    if "str_matches" in checks_def:
        checks.append(Check.str_matches(checks_def["str_matches"]))

    return checks


# Schemas' cache (avoids re-reading JSON file on every message)

_schema_cache: dict[str, DataFrameSchema] = {}

def _get_schema(name: str) -> DataFrameSchema:
    if name not in _schema_cache:
        path = SCHEMAS_DIR / f"{name}.json"
        _schema_cache[name] = _build_schema_from_json(path)
        logger.info(f"Schema loaded and cached: {name}")
    return _schema_cache[name]


# Generic validation function
def _validate(
    payload: dict,
    schema_name: str
) -> tuple[dict | None, list[dict] | None]:
    """
    Validates a payload dict against Pandera JSON schema.

    Returns:
    - (payload_validated, None) if valid
    - (None, errors_list) if invalid

    Errors are structured as list of dict with:
    - field that has failed
    - type of failed check
    - value that caused failure
    - severity: "critical" | "warning"
    """
    try:
        schema = _get_schema(schema_name)
        df = pd.DataFrame([payload])
        validated_df = schema.validate(df, lazy=True)
        return validated_df.to_dict(orient="records")[0], None
    
    except pa.errors.SchemaErrors as exc:
        errors = _parse_errors(exc, schema_name)
        return None, errors
    
    except Exception as e:
        logger.error(f"Unexpected validation error '{schema_name}': {e}")
        return None, [{"field": "unknown", "check": "internal_error",
                       "value": None, "severity": "critical",
                       "message": str(e)}]

def _parse_errors(
    exc: pa.errors.SchemaErrors,
    schema_name: str
) -> list[dict]:
    """
    Converts SchemaErrors in a structured errors list.
    Assigns severity "critical" to vital fields (rmssd, spo2, hr)
    and "warning" to the others.
    """
    # Critical fields - high severity
    critical_fields = {
        "rmssd_ms", "mean_hr_bpm", "mean_spo2_percentage",
        "trunk_inclination_deg", "operator_id", "timestamp_ms"
    }

    errors = []
    failure_cases = exc.failure_cases

    for _, row in failure_cases.iterrows():
        field    = str(row.get("column", "unknown"))
        check    = str(row.get("check",  "unknown"))
        value    = row.get("failure_case", None)
        severity = "critical" if field in critical_fields else "warning"

        errors.append({
            "field":        field,
            "check":        check,
            "value":        value,
            "severity":     severity,
            "schema":       schema_name,
            "message":      f"Field '{field}' fails check '{check}' with value '{value}'"
        })
    
    logger.warning(
        f"Failed '{schema_name}' validation: "
        f"{len(errors)} found errors"
    )
    return errors


# Public module API
def validate_hrv_payload(
    payload: dict
) -> tuple[dict | None, list[dict] | None]:
    """
    Validates aggregated HRV payload against hrv_schema.json.
    Adds a cross-field check: consistency between mean_hr_bpm and mean_rr_ms.
    """
    validated, errors = _validate(payload, "hrv_schema")

    if validated is not None:
        # Cross-field check: HR and RR must be consistent
        # Formula: HR = 60000 / RR -> ±5 bpm tolerance
        expected_hr = 60000.0 / validated["mean_rr_ms"]
        actual_hr = validated["mean_hr_bpm"]
        actual_rr = validated['mean_rr_ms']
        if abs(expected_hr - actual_hr) > 5.0:
            cross_error = {
                "field":    "mean_hr_bpm / mean_rr_ms",
                "check":    "cross_field_consistency",
                "value":    f"HR={actual_hr}, RR={actual_rr} (expected HR≈{expected_hr:.1f})",
                "severity": "warning",
                "schema":   "hrv_schema",
                "message":  "HR and RR interval are not consistent between them"
            }
            logger.warning(cross_error["message"])
            return None, [cross_error]

    return validated, errors

def validate_posture_payload(
    payload: dict
) -> tuple[dict | None, list[dict] | None]:
    """
    Validates aggregated postural payload against posture_schema.json
    """
    return _validate(payload, "posture_schema")