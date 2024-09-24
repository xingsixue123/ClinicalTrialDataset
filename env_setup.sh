#!/bin/bash

# Define variables
ENV_NAME="enroll"
TARGET_FOLDER="data/xml"
PYTHON_VERSION="3.10"
PYTORCH_VERSION="2.3"

# Initialize conda
source "$(conda info --base)/etc/profile.d/conda.sh"

create_conda_env() {
    echo "Creating conda environment '$ENV_NAME' with Python $PYTHON_VERSION..."
    conda create -n "$ENV_NAME" python=$PYTHON_VERSION -y
}

install_pytorch() {
    echo "Installing PyTorch $PYTORCH_VERSION in the conda environment..."
    conda activate "$ENV_NAME"
    conda install pytorch==${PYTORCH_VERSION} torchvision torchaudio -c pytorch -y
    conda deactivate
}

install_dependencies() {
    echo "Installing additional dependencies..."
    conda activate "$ENV_NAME"
    conda install tqdm pandas -y
    conda deactivate
}

setup_environment() {
    echo "Setting up environment..."

    create_conda_env
    install_pytorch
    install_dependencies

    echo "Environment setup complete! Activate it using 'conda activate $ENV_NAME'."
    echo "Deactivate using 'conda deactivate'."
}

# Execute the setup
setup_environment
