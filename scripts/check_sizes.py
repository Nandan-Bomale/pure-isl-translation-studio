from huggingface_hub import HfApi

api = HfApi()
info = api.repo_info(repo_id='silentone0725/Indian_Sign_Language_Data.gov_Rencoded', repo_type='dataset', files_metadata=True)
mp4s = [s for s in info.siblings if s.rfilename.endswith('.mp4')]

sizes = [(s.size or 0) / (1024 * 1024) for s in mp4s]
small_clips = [s for s in mp4s if (s.size or 0) <= 3 * 1024 * 1024]
print(f"Total clips: {len(mp4s)}")
print(f"Clips <= 3 MB: {len(small_clips)}")
total_small_mb = sum((s.size or 0) for s in small_clips) / (1024 * 1024)
print(f"Total size of all <= 3 MB clips: {total_small_mb:.2f} MB ({total_small_mb/1024:.2f} GB)")

# If we take 500 clips <= 2.5 MB:
subset_500 = [s for s in mp4s if 0.4 <= (s.size or 0) / (1024*1024) <= 2.5][:500]
size_500_mb = sum((s.size or 0) for s in subset_500) / (1024 * 1024)
print(f"500 diverse clips size: {size_500_mb:.2f} MB")
