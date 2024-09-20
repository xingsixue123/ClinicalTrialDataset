#!/bin/bash

URL="https://clinicaltrials.gov/AllPublicXML.zip"
TARGET_FOLDER="data"
TARGET_XML="data/xml"
CSV_URL="https://raw.githubusercontent.com/futianfan/clinical-trial-outcome-prediction/refs/heads/main/IQVIA/trial_outcomes_v1.csv"


mkdir -p "$TARGET_FOLDER"
mkdir -p "$TARGET_XML"
wget "$URL" -O "$TARGET_XML/AllPublicXML.zip"

# Check if the download was successful
if [ $? -eq 0 ]; then
    echo "File downloaded successfully and saved to $TARGET_XML/AllPublicXML.zip"
    
    unzip "$TARGET_XML/AllPublicXML.zip" -d "$TARGET_XML/trials"
    find "$TARGET_XML/trials" -name "NCT*.xml" | sort > "$TARGET_XML/trials/all_xml.txt"

    echo "XML files have been extracted and listed in $TARGET_XML/trials/all_xml.txt"

    wget -O "$TARGET_FOLDER/IQVIA_trial_outcomes.csv" "$CSV_URL"
    
    if [ $? -eq 0 ]; then
        echo "CSV file downloaded successfully and saved to $TARGET_FOLDER/IQVIA_trial_outcomes.csv"
    else
        echo "Failed to download the CSV file."
    fi
else
    echo "Failed to download file. Please refer to README: Issues."
fi
