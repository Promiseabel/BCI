import mne
import os
from moabb.datasets.bnci import BNCI2014001

# Create a local 'data' folder if it doesn't exist
os.makedirs('data', exist_ok=True)

# Tell MNE to use your local folder instead of the default home directory
mne.set_config('MNE_DATA', os.path.abspath('data'))

# Now, when you run your moabb code, it will download/cache files here
dataset = BNCI2014001()
data = dataset.get_data(subjects=[1])

# Access the dict for subject 1
subject_data = data[1]

# List the keys to see what the session names are
print(f"Sessions: {subject_data.keys()}")

# Grab the first session dynamically
session_name = list(subject_data.keys())[0]
raw = subject_data[session_name]

# Now this will work:
print(raw.ch_names)
raw.plot(duration=5, n_channels=10)