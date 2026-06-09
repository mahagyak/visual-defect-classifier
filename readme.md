# MVTec Anomaly Detection Sandbox

A simple, containerized PyTorch workspace for extracting and analyzing feature embeddings from the MVTec dataset.

## Setup & Local Secrets

To keep your unique MVTec download link safe and out of GitHub source control, this project uses a local text file to store credentials.

1. Create a file named `dataset_url.txt` in the root folder.
2. Paste your unique download link directly into it:
   ```bash
   echo "https://www.mvtec.com/download/your-link/bottle.tar.xz" > dataset_url.txt