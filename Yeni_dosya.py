
import os
def next_indexed_path(base_dir: str, stem: str, ext: str):
    """
    base_dir/stem{_k}.ext olacak şekilde var olmayan ilk dosya yolunu döndürür.
    Örn: stem='jsbsim_sac', ext='.zip' -> jsbsim_sac.zip, jsbsim_sac_1.zip, ...
    """
    os.makedirs(base_dir, exist_ok=True)
    path = os.path.join(base_dir, f"{stem}{ext}")
    if not os.path.exists(path):
        return path
    i = 1
    while True:
        cand = os.path.join(base_dir, f"{stem}_{i}{ext}")
        if not os.path.exists(cand):
            return cand
        i += 1



from datetime import datetime

def make_run_dir(root: str, prefix: str = "run_"):
    """
    root/prefixYYYYmmdd_HHMMSS şeklinde benzersiz bir klasör oluşturur.
    Örn: telemetry/rollout_videos/run_20250827_141522
    """
    run_name = prefix + datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(root, run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir