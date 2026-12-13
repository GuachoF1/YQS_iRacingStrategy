from dataclasses import dataclass

@dataclass
class PaceModel:
    """
    Predicts realistic lap time for any lap in a stint given tire age and fuel load,
    with built-in hooks for track temperature, weather, and driver pace.
    """
    outlap_warmup_s: float = 1.2
    linear_deg_s_per_lap: float = 0.035
    cliff_start_lap: int = 45
    cliff_extra_s_per_lap: float = 0.08
    fuel_weight_penalty_s_per_l: float = 0.0035
    # Future hooks
    ref_track_temp_c: float = 28.0
    current_track_temp_c: float = 28.0
    temp_sensitivity_s_per_c: float = 0.0
    weather_multiplier: float = 1.0

    def tire_age_penalty(self, tire_age_laps: int) -> float:
        warmup = self.outlap_warmup_s if tire_age_laps == 0 else 0.0
        linear = self.linear_deg_s_per_lap * tire_age_laps
        cliff_laps = max(0, tire_age_laps - self.cliff_start_lap)
        cliff = self.cliff_extra_s_per_lap * cliff_laps
        return warmup + linear + cliff

    def fuel_weight_penalty(self, fuel_in_tank_l: float) -> float:
        return max(0.0, fuel_in_tank_l) * self.fuel_weight_penalty_s_per_l

    def environment_penalty(self, base_lap_time_s: float) -> float:
        weather_delta = base_lap_time_s * (self.weather_multiplier - 1.0)
        temp_delta = self.temp_sensitivity_s_per_c * (self.current_track_temp_c - self.ref_track_temp_c)
        return weather_delta + temp_delta

    def predict_lap_time(
        self,
        base_lap_time_s: float,
        lico_penalty_s: float,
        tire_age_laps: int,
        fuel_in_tank_l: float = 0.0,
        driver_pace_delta_s: float = 0.0,
        traffic_loss_s: float = 0.0,
    ) -> float:
        return (
            base_lap_time_s
            + self.environment_penalty(base_lap_time_s)
            + self.tire_age_penalty(tire_age_laps)
            + self.fuel_weight_penalty(fuel_in_tank_l)
            + lico_penalty_s
            + driver_pace_delta_s
            + traffic_loss_s
        )
