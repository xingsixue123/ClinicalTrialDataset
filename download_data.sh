#!/bin/bash

# Define variables
source "./config.sh"

mkdir -p "$DATA_FOLDER"
mkdir -p "$XML_FOLDER"
mkdir -p "$PKL_FOLDER"
wget "$XML_URL" -O "$XML_FOLDER/AllPublicXML.zip"

# Check if the download was successful
if [ $? -eq 0 ]; then
    echo "File downloaded successfully and saved to $XML_FOLDER/AllPublicXML.zip"
    
    unzip "$XML_FOLDER/AllPublicXML.zip" -d "$XML_FOLDER/trials"
    find "$XML_FOLDER/trials" -name "NCT*.xml" | sort > "$XML_FOLDER/trials/all_xml.txt"

    echo "XML files have been extracted and listed in $XML_FOLDER/trials/all_xml.txt"

    wget -O "$TARGET_FOLDER/IQVIA_trial_outcomes.csv" "$CSV_URL"
    
    if [ $? -eq 0 ]; then
        echo "CSV file downloaded successfully and saved to $DATA_FOLDER/IQVIA_trial_outcomes.csv"
    else
        echo "Failed to download the CSV file."
    fi
else
    echo "Failed to download file. Please refer to README: Issues."
fi
