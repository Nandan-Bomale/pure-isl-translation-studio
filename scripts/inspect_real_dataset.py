from huggingface_hub import HfApi
import re

api = HfApi()
info = api.repo_info(repo_id='silentone0725/Indian_Sign_Language_Data.gov_Rencoded', repo_type='dataset', files_metadata=True)
mp4s = [s for s in info.siblings if s.rfilename.endswith('.mp4')]
print('Total MP4s:', len(mp4s))

print('\nFirst 25 files with text labels and sizes:')
for s in mp4s[:25]:
    f = s.rfilename
    name = f.split('/')[-1].replace('.mp4', '').replace('_', ' ')
    size_mb = (s.size or 0) / (1024 * 1024)
    print(f'  {f} ({size_mb:.2f} MB) -> "{name}"')
