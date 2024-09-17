#!/bin/bash

# Define the URL and target folder
URL="https://clinicaltrials.gov/AllPublicXML.zip"
TARGET_FOLDER="data/xml"

# Create the target folder if it doesn't exist
mkdir -p "$TARGET_FOLDER"

# Download the file into the target folder
wget "$URL" -O "$TARGET_FOLDER/AllPublicXML.zip"

# Check if the download was successful
if [ $? -eq 0 ]; then
    echo "File downloaded successfully and saved to $TARGET_FOLDER/AllPublicXML.zip"
else
    echo "Failed to download file."
fi
