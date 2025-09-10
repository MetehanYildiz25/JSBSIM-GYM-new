# tools/video_every_10th_callback.py
import os
import numpy as np
import imageio.v2 as imageio
import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback

class EveryNthEpisodeRecorder(BaseCallback):
    """
    Eğitim sürerken her N'inci bölümü (10, 20, 30, ...) AYRI bir env üzerinde
    politikayı kullanarak baştan sona uçurur ve MP4 olarak kaydeder.
    Training env'e reset/step atılmaz; eğitim akışı bozulmaz.
    """
    def __init__(self,
                 env_id: str = "JSBSim-v0",
                 n: int = 10,
                 out_dir: str = "telemetry/rollout_videos",
                 fps: int = 30,
                 step_stride: int = 1,
                 max_steps: int | None = 1200,
                 verbose: int = 1):
        super().__init__(verbose)
        self.env_id = env_id
        self.n = max(1, int(n))
        self.out_dir = out_dir
        self.fps = fps
        self.step_stride = max(1, int(step_stride))
        self.max_steps = max_steps
        os.makedirs(self.out_dir, exist_ok=True)
        self._episode_count = 0

    def _on_step(self) -> bool:
        # VecEnv'de bir adımda birden fazla done olabilir
        dones = self.locals.get("dones", None)
        if dones is None:
            return True

        ended = int(np.sum(dones))
        if ended > 0:
            self._episode_count += ended
            if self._episode_count % self.n == 0:
                self._record_episode(self._episode_count)
        return True

    def _record_episode(self, ep_num: int):
        if self.verbose:
            print(f"[Recorder] {ep_num}. bölümü kaydediyorum...")

        rec_env = gym.make(self.env_id)  # AYRI env
        frames = []
        steps = 0
        try:
            obs, _ = rec_env.reset()
            done = False
            truncated = False
            while not (done or truncated):
                # o anki eğitim politikasını kullan
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, done, truncated, _ = rec_env.step(action)
                if steps % self.step_stride == 0:
                    frame = rec_env.unwrapped.render(mode="rgb_array")
 
                    if frame is not None:
                        frames.append(frame)
                steps += 1
                if self.max_steps is not None and steps >= self.max_steps:
                    break
        finally:
            rec_env.close()

        out_path = os.path.join(self.out_dir, f"episode_{ep_num:06d}.mp4")
        if frames:
            imageio.mimsave(out_path, frames, fps=self.fps)
            if self.verbose:
                print(f"[Recorder] -> {out_path} ({len(frames)} kare)")
        else:
            if self.verbose:
                print("[Recorder] Uyarı: hiç kare yakalanamadı!")
