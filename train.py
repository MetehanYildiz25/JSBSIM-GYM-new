import os
from os import path
import gymnasium as gym

import jsbsim_gym.jsbsim_gym  # env register
from jsbsim_gym.features import JSBSimFeatureExtractor
from stable_baselines3 import SAC

# Hedef başlangıçlarını CSV'ye yazan wrapper
from start_goal_logger_wrapper import GoalAtEpisodeStartLogger

# Her 10. bölümde video alan callback (AYRI ENV açar, eğitimi bozmaz)
from video_every_10th_callback import EveryNthEpisodeRecorder

from Yeni_dosya import next_indexed_path,make_run_dir 
import torch

policy_kwargs = dict(
    features_extractor_class=JSBSimFeatureExtractor
)

# ---- ENV ----
env = gym.make("JSBSim-v0")
env = GoalAtEpisodeStartLogger(env, save_dir="telemetry/goals")

log_path = path.join(path.abspath(path.dirname(__file__)), 'logs')



video_root = os.path.join("telemetry", "rollout_videos")
run_video_dir = make_run_dir(video_root)   # örn: telemetry/rollout_videos/run_20250827_141522
print(f"[VIDEO] Kayıt klasörü: {run_video_dir}")



# ---- VIDEO CALLBACK (her 10. bölüm) ----
video_cb = EveryNthEpisodeRecorder(
    env_id="JSBSim-v0",
    n=10,
    out_dir=run_video_dir,     # ⬅️ her eğitim için benzersiz klasör
    fps=30,
    step_stride=1,
    max_steps=2000,
    verbose=1,
)


# ---- MODEL ----
model = SAC(
    'MlpPolicy',
    env,
    verbose=1,
    policy_kwargs=policy_kwargs,
    tensorboard_log=log_path,
    gradient_steps=-1,
    device='cuda'
)

# # Eğer KALDIĞIN yerden devam etmek istiyorsan bu kısmı aç (üstteki model tanımını kapat):
# model = SAC.load(
#     "models/jsbsim_sac", 
#     env=env,
#     tensorboard_log=log_path,
#     device='cuda'
# )
# if os.path.exists("models/jsbsim_sac_buffer"):
#     model.load_replay_buffer("models/jsbsim_sac_buffer")

if torch.cuda.is_available():
    print(f"[CUDA] GPU kullanılıyor: {torch.cuda.get_device_name(0)}")
else:
    print("[CUDA] GPU bulunamadı, CPU ile devam ediliyor")

# ---- TRAIN ----
try:
    model.learn(total_timesteps=4_500_000, callback=video_cb)
finally:
    models_dir = "models"
    model_path = next_indexed_path(models_dir, "jsbsim_sac", ".zip")
    stem = os.path.splitext(os.path.basename(model_path))[0]
    buffer_path = os.path.join(models_dir, f"{stem}_buffer.pkl")
    model.save(model_path)
    model.save_replay_buffer(buffer_path)
    print(f"[SAVE] Model:  {model_path}")
    print(f"[SAVE] Buffer: {buffer_path}")