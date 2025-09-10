# start_goal_logger_wrapper.py  (GÜNCEL)
import os, csv, time, math
import numpy as np
import gymnasium as gym

DEG = 180.0 / math.pi
R   = 6_378_100.0  # m

class GoalAtEpisodeStartLogger(gym.Wrapper):
    """
    Her bölüm (reset) başında TEK satır yazar:
    episode, goal_lat_deg, goal_lon_deg, goal_alt_m
    """
    def __init__(self, env, save_dir="telemetry/goals"):
        super().__init__(env)
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.save_dir, f"run_{ts}.csv")
        self._init_csv()
        self.episode = 0

    def _init_csv(self):
        new_file = not os.path.exists(self.path)
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if new_file:
            self._w.writerow(["episode", "goal_lat_deg", "goal_lon_deg", "goal_alt_m"])

    def reset(self, *, seed=None, options=None):
        # Normal reset: hedef burada rastgelelenir
        obs, info = self.env.reset(seed=seed, options=options)

        # ---- Taban ortama in (TimeLimit, Monitor vs. bypass) ----
        base_env = self.env.unwrapped

        # JSBSim'ten merkez LLA
        lat_rad = float(base_env.simulation.get_property_value("position/lat-gc-rad"))
        lon_rad = float(base_env.simulation.get_property_value("position/long-gc-rad"))
        alt_m   = float(base_env.simulation.get_property_value("position/h-sl-meters"))
        c_lat_deg, c_lon_deg, c_alt_m = lat_rad*DEG, lon_rad*DEG, alt_m

        # Hedef (merkeze göre metre)
        dx, dy, dz = np.array(getattr(base_env, "goal", [0,0,0]), dtype=float).tolist()

        # Hedefin yaklaşık LLA'sı
        g_lat_deg = c_lat_deg + (dx / R) * DEG
        g_lon_deg = c_lon_deg + (dy / R) * DEG
        g_alt_m   = c_alt_m   + dz

        # Tek satır yaz
        self._w.writerow([self.episode, g_lat_deg, g_lon_deg, g_alt_m])
        self._f.flush()

        self.episode += 1
        return obs, info

    def close(self):
        try:
            if getattr(self, "_f", None):
                self._f.close()
        finally:
            return super().close()
