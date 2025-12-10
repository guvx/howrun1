import os
import time
import json
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback

# Configuration - Set this to True if using cloud storage
USE_CLOUD_STORAGE = False  # Set to True when using S3/cloud storage
CLOUD_PROVIDER = "s3"  # Options: "s3", "gcs", "azure"

# Cloud storage credentials (set via environment variables)
AWS_BUCKET_NAME = os.environ.get("AWS_BUCKET_NAME", "your-bucket-name")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

# -----------------------------
# Live frame saver with cloud support
# -----------------------------
class LiveFrameSaver:
    def __init__(self, path="static/latest_frame.jpg", use_cloud=False):
        self.path = path
        self.use_cloud = use_cloud
        
        # Create local directory if not using cloud
        if not use_cloud:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Initialize cloud client if needed
        if use_cloud:
            self._init_cloud_client()
    
    def _init_cloud_client(self):
        """Initialize cloud storage client"""
        try:
            if CLOUD_PROVIDER == "s3":
                import boto3
                self.s3_client = boto3.client('s3', region_name=AWS_REGION)
                print(f"[INFO] Initialized AWS S3 client for bucket: {AWS_BUCKET_NAME}")
            elif CLOUD_PROVIDER == "gcs":
                from google.cloud import storage
                self.gcs_client = storage.Client()
                self.bucket = self.gcs_client.bucket(AWS_BUCKET_NAME)
                print(f"[INFO] Initialized Google Cloud Storage client")
            else:
                print(f"[WARNING] Cloud provider {CLOUD_PROVIDER} not implemented, falling back to local")
                self.use_cloud = False
        except Exception as e:
            print(f"[ERROR] Failed to initialize cloud storage: {e}")
            print("[INFO] Falling back to local storage")
            self.use_cloud = False
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
    
    def save(self, frame):
        """Save frame to local or cloud storage"""
        if frame is None:
            return
        
        try:
            import imageio
            
            if self.use_cloud:
                self._save_to_cloud(frame)
            else:
                # Save locally
                imageio.imwrite(self.path, frame)
        except Exception as e:
            print(f"[WARNING] Failed to save frame: {e}")
    
    def _save_to_cloud(self, frame):
        """Upload frame to cloud storage"""
        import imageio
        import io
        
        try:
            # Save frame to bytes buffer
            buffer = io.BytesIO()
            imageio.imwrite(buffer, frame, format='jpg')
            buffer.seek(0)
            
            if CLOUD_PROVIDER == "s3":
                # Upload to S3
                self.s3_client.upload_fileobj(
                    buffer,
                    AWS_BUCKET_NAME,
                    'latest_frame.jpg',
                    ExtraArgs={'ContentType': 'image/jpeg'}
                )
            elif CLOUD_PROVIDER == "gcs":
                # Upload to Google Cloud Storage
                blob = self.bucket.blob('latest_frame.jpg')
                blob.upload_from_file(buffer, content_type='image/jpeg')
            
        except Exception as e:
            print(f"[WARNING] Cloud upload failed: {e}")

# -----------------------------
# Metrics saver callback with cloud support
# -----------------------------
class MetricsCallback(BaseCallback):
    def __init__(self, metrics_path="static/metrics.json", use_cloud=False, verbose=0):
        super().__init__(verbose)
        self.metrics_path = metrics_path
        self.use_cloud = use_cloud
        self.episode_rewards = []
        self.episode_lengths = []
        self.start_time = time.time()
        
        # Initialize cloud client if needed
        if use_cloud:
            self._init_cloud_client()
        else:
            os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    
    def _init_cloud_client(self):
        """Initialize cloud storage client for metrics"""
        try:
            if CLOUD_PROVIDER == "s3":
                import boto3
                self.s3_client = boto3.client('s3', region_name=AWS_REGION)
            elif CLOUD_PROVIDER == "gcs":
                from google.cloud import storage
                self.gcs_client = storage.Client()
                self.bucket = self.gcs_client.bucket(AWS_BUCKET_NAME)
        except Exception as e:
            print(f"[ERROR] Failed to initialize cloud storage for metrics: {e}")
            self.use_cloud = False
            os.makedirs(os.path.dirname(self.metrics_path), exist_ok=True)
    
    def _on_step(self) -> bool:
        # Get episode info from VecMonitor
        if len(self.model.ep_info_buffer) > 0:
            for info in self.model.ep_info_buffer:
                self.episode_rewards.append(info['r'])
                self.episode_lengths.append(info['l'])
        
        # Save metrics every 100 steps
        if self.n_calls % 100 == 0:
            self._save_metrics()
        
        return True
    
    def _save_metrics(self):
        """Save metrics to local or cloud storage"""
        metrics = {
            "timestep": int(self.num_timesteps),
            "episodes": len(self.episode_rewards),
            "mean_reward": float(sum(self.episode_rewards[-100:]) / len(self.episode_rewards[-100:])) if self.episode_rewards else 0.0,
            "best_reward": float(max(self.episode_rewards)) if self.episode_rewards else 0.0,
            "recent_reward": float(self.episode_rewards[-1]) if self.episode_rewards else 0.0,
            "mean_length": float(sum(self.episode_lengths[-100:]) / len(self.episode_lengths[-100:])) if self.episode_lengths else 0.0,
            "training_time": int(time.time() - self.start_time),
            "fps": float(self.num_timesteps / (time.time() - self.start_time)) if time.time() - self.start_time > 0 else 0.0
        }
        
        try:
            if self.use_cloud:
                self._save_to_cloud(metrics)
            else:
                # Save locally
                with open(self.metrics_path, 'w') as f:
                    json.dump(metrics, f)
        except Exception as e:
            print(f"[WARNING] Failed to save metrics: {e}")
    
    def _save_to_cloud(self, metrics):
        """Upload metrics to cloud storage"""
        import io
        
        try:
            # Convert metrics to JSON bytes
            metrics_json = json.dumps(metrics)
            buffer = io.BytesIO(metrics_json.encode('utf-8'))
            buffer.seek(0)
            
            if CLOUD_PROVIDER == "s3":
                # Upload to S3
                self.s3_client.upload_fileobj(
                    buffer,
                    AWS_BUCKET_NAME,
                    'metrics.json',
                    ExtraArgs={'ContentType': 'application/json'}
                )
            elif CLOUD_PROVIDER == "gcs":
                # Upload to Google Cloud Storage
                blob = self.bucket.blob('metrics.json')
                blob.upload_from_file(buffer, content_type='application/json')
                
        except Exception as e:
            print(f"[WARNING] Cloud metrics upload failed: {e}")

# -----------------------------
# Environment wrapper to save frames
# -----------------------------
class FrameWrapper(gym.Wrapper):
    def __init__(self, env, saver):
        super().__init__(env)
        self.saver = saver
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self.env.render()
        self.saver.save(frame)
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        frame = self.env.render()
        self.saver.save(frame)
        return obs, reward, terminated, truncated, info

# -----------------------------
# Main training
# -----------------------------
def main():
    env_id = "BipedalWalker-v3"
    timesteps = 1_000_000
    
    # Print configuration
    print(f"[INFO] Cloud storage: {'ENABLED' if USE_CLOUD_STORAGE else 'DISABLED'}")
    if USE_CLOUD_STORAGE:
        print(f"[INFO] Cloud provider: {CLOUD_PROVIDER}")
        print(f"[INFO] Bucket: {AWS_BUCKET_NAME}")
    
    # Initialize frame saver with cloud support
    frame_saver = LiveFrameSaver(
        path="static/latest_frame.jpg",
        use_cloud=USE_CLOUD_STORAGE
    )
    
    # Create environment
    env = gym.make(env_id, render_mode="rgb_array")
    env = FrameWrapper(env, frame_saver)
    vec_env = DummyVecEnv([lambda: env])
    vec_env = VecMonitor(vec_env)
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    
    # Create PPO model
    model = PPO("MlpPolicy", vec_env, verbose=1, device=device)
    
    # Create metrics callback with cloud support
    metrics_callback = MetricsCallback(
        metrics_path="static/metrics.json",
        use_cloud=USE_CLOUD_STORAGE
    )
    
    print("[INFO] Training started...")
    print(f"[INFO] Total timesteps: {timesteps:,}")
    
    # Train the model
    model.learn(total_timesteps=timesteps, callback=metrics_callback)
    
    print("[INFO] Training completed. Saving model...")
    model.save("ppo_final")
    
    vec_env.close()
    print("[INFO] Finished!")

if __name__ == "__main__":
    main()