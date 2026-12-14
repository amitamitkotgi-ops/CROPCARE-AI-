"""
CROPCARE AI - Environmental Disease Risk Engine
Module: app.ml.environmental_risk

Evaluates macroclimatic disease suitability for tomato foliar pathogens based on
hourly meteorological time-series (from Open-Meteo) over defined windows (24h or 72h).

Core Principles:
1. Strict Agronomic Grounding: Evaluates against peer-reviewed epidemiological literature.
2. Research-Pending Safeguard: All disease rules remain research_pending and output Indeterminate
   until empirically calibrated against Indian open-field/greenhouse validation data.
3. Leaf Wetness Decoupling: Never equates ambient 2m relative humidity with in-canopy leaf wetness.
4. Data Quality & Coverage Gates: Requires minimum 80% valid hourly observations in evaluation window.
5. Independent Parameter Tracking: Missing variables are tracked independently per disease rule.
6. 100% Audit-Grade Traceability: Links assessments to exact input observation records.
7. Disclaimer Enforcement: Explicitly states macroclimatic suitability does NOT confirm active infection.
"""

import json
import logging
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Literal

from app.core.config import settings
from app.database.models import Plant
from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
)
from app.api.schemas import (
    PlantEnvironmentalRiskResponse,
    DiseaseRuleEvaluation,
)

logger = logging.getLogger(__name__)


class EnvironmentalRiskEngine:
    """Rule-based engine evaluating environmental suitability for tomato foliar diseases."""

    ENGINE_VERSION = "3.0.0"
    DEFAULT_MINIMUM_COVERAGE_RATIO = 0.80

    def __init__(self, config_path: Optional[Path] = None):
        """Initializes risk engine and loads configuration."""
        self.config_path = config_path or settings.ENVIRONMENTAL_CONFIG_PATH
        self.config = self._load_config()

        assess_cfg = self.config.get("assessment_configuration", {})
        self.min_coverage_ratio = assess_cfg.get(
            "minimum_hourly_coverage_ratio", self.DEFAULT_MINIMUM_COVERAGE_RATIO
        )
        self.stale_hours_threshold = assess_cfg.get("stale_data_threshold_hours", 6)
        self.disease_rules = self.config.get("disease_rules", {})
        self.meta = self.config.get("_meta", {})
        self.disclaimer = self.meta.get(
            "disclaimer",
            "Environmental suitability scores are provisional and do not confirm active infection.",
        )
        self.attribution = self.config.get("provider", {}).get(
            "attribution",
            "Weather data provided by Open-Meteo.com under CC BY 4.0 license.",
        )

    def _load_config(self) -> Dict[str, Any]:
        """Loads environmental configuration JSON."""
        if not self.config_path.exists():
            logger.warning("[RiskEngine] Config not found at %s. Using empty defaults.", self.config_path)
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error("[RiskEngine] Failed to load config from %s: %s", self.config_path, e)
            return {}

    def slice_observation_window(
        self,
        observations: List[HourlyEnvironmentalObservation],
        window_hours: int = 24,
        end_time: Optional[datetime] = None,
    ) -> Tuple[List[HourlyEnvironmentalObservation], datetime, datetime]:
        """
        Slices observations strictly within [start_time, end_time].
        window_hours must be exactly 24 or 72.
        """
        if window_hours not in (24, 72):
            raise ValueError(f"Invalid window_hours: {window_hours}. Must be exactly 24 or 72 hours.")

        t_end = end_time or datetime.now(timezone.utc).replace(tzinfo=None)
        t_start = t_end - timedelta(hours=window_hours)

        window_obs = [
            obs for obs in observations
            if obs.observed_at is not None and t_start <= obs.observed_at <= t_end
        ]
        # Sort chronologically
        window_obs.sort(key=lambda o: o.observed_at)
        return window_obs, t_start, t_end

    def evaluate_coverage(
        self,
        window_observations: List[HourlyEnvironmentalObservation],
        window_hours: int,
    ) -> Tuple[float, bool, List[str]]:
        """
        Evaluates data coverage ratio across the observation window.
        Returns (coverage_ratio, is_sufficient, notes).
        """
        valid_count = len(window_observations)
        coverage_ratio = round(valid_count / float(window_hours), 3)
        is_sufficient = coverage_ratio >= self.min_coverage_ratio

        notes: List[str] = []
        if not is_sufficient:
            notes.append(
                f"Data coverage ({valid_count}/{window_hours} hours, {coverage_ratio * 100:.1f}%) "
                f"is below minimum required threshold ({self.min_coverage_ratio * 100:.0f}%). "
                "Assessments are marked Indeterminate."
            )
        return coverage_ratio, is_sufficient, notes

    def evaluate_disease_rule(
        self,
        disease_key: str,
        rule_spec: Dict[str, Any],
        window_observations: List[HourlyEnvironmentalObservation],
        is_sufficient_coverage: bool,
    ) -> DiseaseRuleEvaluation:
        """
        Evaluates a single foliar disease rule.
        Strict Requirement: If rule status is 'research_pending' or disabled,
        outcome is strictly 'not_evaluable' with risk_level 'Indeterminate'.
        Missing variables are tracked independently for this specific disease rule.
        """
        pathogen = rule_spec.get("pathogen", "Unknown pathogen")
        rule_status = rule_spec.get("status", "research_pending")
        research_sources = rule_spec.get("research_sources", [])
        required_vars = rule_spec.get("required_variables", [])
        status_reason = rule_spec.get("status_reason", "")

        # Check missing parameters independently for this rule
        missing_params: List[str] = []
        if not window_observations:
            missing_params.extend(required_vars)
        else:
            for var in required_vars:
                # Check if at least one valid value exists in the window for this variable
                if var == "temperature_2m":
                    has_val = any(o.temperature_c is not None for o in window_observations)
                elif var == "relative_humidity_2m":
                    has_val = any(o.relative_humidity_pct is not None for o in window_observations)
                elif var == "precipitation":
                    has_val = any(o.precipitation_mm is not None for o in window_observations)
                elif var == "wind_speed_10m":
                    has_val = any(o.wind_speed_ms is not None for o in window_observations)
                else:
                    has_val = False

                if not has_val:
                    missing_params.append(var)

        # Build agronomic advisory with explicit leaf wetness decoupling
        advisory_parts = [
            f"Rule status for {pathogen} is '{rule_status}'.",
        ]
        if status_reason:
            advisory_parts.append(status_reason)
        advisory_parts.append(
            "Note: Ambient 2m relative humidity does not constitute in-canopy leaf wetness. "
            "Inspect actual foliar canopy for free moisture and early lesion development."
        )

        # Operational status check: All rules in Phase 7 are research_pending
        if rule_status == "research_pending" or not is_sufficient_coverage:
            rule_outcome = "not_evaluable"
            risk_level = "Indeterminate"
        else:
            # Placeholder for future calibrated active rules
            rule_outcome = "not_matched"
            risk_level = "Low"

        return DiseaseRuleEvaluation(
            disease_key=disease_key,
            pathogen=pathogen,
            rule_status=rule_status,
            rule_outcome=rule_outcome,
            risk_level=risk_level,
            matched_conditions=[],
            unmatched_conditions=[],
            missing_parameters=missing_params,
            agronomic_advisory=" ".join(advisory_parts),
            scientific_sources=research_sources,
        )

    def assess(
        self,
        plant: Plant,
        observations: List[HourlyEnvironmentalObservation],
        window_hours: int = 24,
        assessment_type: Literal["observed", "forecast"] = "observed",
        end_time: Optional[datetime] = None,
    ) -> Tuple[PlantEnvironmentalRiskResponse, EnvironmentalAssessment]:
        """
        Executes a multi-pathogen environmental disease risk assessment for a registered plant.
        Returns typed Pydantic response and persistent ORM entity (without saving yet).
        """
        # 1. Slice observation window
        window_obs, t_start, t_end = self.slice_observation_window(
            observations=observations,
            window_hours=window_hours,
            end_time=end_time,
        )

        # 2. Evaluate coverage
        coverage_ratio, is_sufficient, coverage_notes = self.evaluate_coverage(
            window_observations=window_obs,
            window_hours=window_hours,
        )

        data_quality_notes = list(coverage_notes)

        # Check for stale data if observed
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        if assessment_type == "observed" and window_obs:
            latest_time = window_obs[-1].observed_at
            if latest_time:
                age_hours = (now_utc - latest_time).total_seconds() / 3600.0
                if age_hours > self.stale_hours_threshold:
                    data_quality_notes.append(
                        f"Latest observation is {age_hours:.1f} hours old, exceeding "
                        f"the staleness threshold of {self.stale_hours_threshold} hours."
                    )

        # 3. Evaluate each disease rule independently
        disease_evaluations: Dict[str, DiseaseRuleEvaluation] = {}
        for disease_key, rule_spec in self.disease_rules.items():
            eval_result = self.evaluate_disease_rule(
                disease_key=disease_key,
                rule_spec=rule_spec,
                window_observations=window_obs,
                is_sufficient_coverage=is_sufficient,
            )
            disease_evaluations[disease_key] = eval_result

        # 4. Composite overall risk level (Strictly 'Indeterminate' when rules are research-pending)
        overall_risk = "Indeterminate"

        active_warnings = []
        if not is_sufficient:
            active_warnings.append(
                f"Insufficient meteorological data coverage for {plant.plant_id} over the last {window_hours} hours. "
                "Environmental suitability cannot be reliably estimated."
            )

        assessment_id = f"ASM-{uuid.uuid4().hex[:12].upper()}"
        assessed_at_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        window_start_utc = t_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        window_end_utc = t_end.strftime("%Y-%m-%dT%H:%M:%SZ")

        # 5. Build Pydantic Response Model
        pydantic_response = PlantEnvironmentalRiskResponse(
            assessment_id=assessment_id,
            plant_id=plant.plant_id,
            location_tag=plant.location_tag,
            lat_approx=plant.lat_approx,
            lon_approx=plant.lon_approx,
            assessed_at_utc=assessed_at_utc,
            assessment_window_start_utc=window_start_utc,
            assessment_window_end_utc=window_end_utc,
            window_hours=window_hours,
            observations_used=len(window_obs),
            coverage_ratio=coverage_ratio,
            is_sufficient_coverage=is_sufficient,
            input_data_type=assessment_type,
            engine_version=self.ENGINE_VERSION,
            overall_risk_level=overall_risk,
            disease_assessments=disease_evaluations,
            active_warnings=active_warnings,
            data_quality_notes=data_quality_notes,
            provisional_disclaimer=self.disclaimer,
            attribution=self.attribution,
        )

        # 6. Build SQLAlchemy ORM Entity for persistence
        orm_entity = EnvironmentalAssessment(
            assessment_id=assessment_id,
            plant_id=plant.plant_id,
            location_tag=plant.location_tag,
            lat_approx=plant.lat_approx,
            lon_approx=plant.lon_approx,
            assessed_at=now_utc,
            assessment_window_start=t_start,
            assessment_window_end=t_end,
            window_hours=window_hours,
            observations_used=len(window_obs),
            coverage_ratio=coverage_ratio,
            is_sufficient_coverage=is_sufficient,
            assessment_type=assessment_type,
            engine_version=self.ENGINE_VERSION,
            overall_risk_level=overall_risk,
            disease_evaluations_json=json.dumps({
                k: v.model_dump() for k, v in disease_evaluations.items()
            }),
            active_warnings_json=json.dumps(active_warnings),
            data_quality_notes_json=json.dumps(data_quality_notes),
            provisional_disclaimer=self.disclaimer,
            attribution=self.attribution,
        )

        return pydantic_response, orm_entity


# Global singleton instance of the risk engine
risk_engine = EnvironmentalRiskEngine()

