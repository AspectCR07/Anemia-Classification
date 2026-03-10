# Instructions for Fine-Tuning Anemia Model

These instructions are to train the Deep Learning model on the anemia conjunctiva dataset using a GPU.

## Prerequisites
- A system with a dedicated GPU (NVIDIA recommended).
- Python 3.9+ installed.

## Setup Steps

1. **Clone/Copy the Project**
   Make sure you have the entire project directory, specifically:
   - `dataset anemia/` (containing `India` and `Italy` folders with subfolders and Excel files)
   - `train_dl_model.py`
   - `train_requirements.txt`

2. **Create a Virtual Environment (Optional but Recommended)**
   ```bash
   python -m venv .venv
   ```
   Activate it:
   - **Windows:** `.venv\Scripts\activate`
   - **Linux/Mac:** `source .venv/bin/activate`

3. **Install Dependencies**
   Run the following command to install required Deep Learning libraries (PyTorch, Transformers, Accelerate, etc.):
   ```bash
   pip install -r train_requirements.txt
   ```

4. **Run the Training Script**
   Execute the training script. This will curate the dataset, run it through the Vision Transformer, and fine-tune it over 5 epochs:
   ```bash
   python train_dl_model.py
   ```
   *Note: This might take some time depending on your GPU.*

5. **Retrieve the Model Weights**
   Once the script finishes successfully, it will create a folder named `fine_tuned_vit_model` in the root directory.
   
6. **Deploy the Model**
   Copy the entire `fine_tuned_vit_model` directory and send it back to the main project folder. 
   Rename the sent folder to `fine_tuned_vit` and place it inside the `api/` directory so the path looks like:
   `api/fine_tuned_vit/`

Once placed there, starting the FastAPI server will automatically load the genuine weights!
