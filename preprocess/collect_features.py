"""
    age_dict = { nct_id: [min_age, max_age, span] }

    location_dict = {
        nct_id: {"countries": countries, 
                "states": states, 
                "cities": cities
                }
    }

"""

# from datetime import datetime
from xml.etree import ElementTree as ET
import pickle
import re
from tqdm import tqdm
# import pandas as pd
from config import XML_FOLDER, PKL_FOLDER

def save_dict(file, file_path):
    with open(file_path, 'wb') as f:
        pickle.dump(file, f)

def load_dict(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def parse_age(age_text):

    if age_text == '' or age_text == 'N/A':
        return -1
    age = int(age_text.split()[0])
    return age

def xmlfile2str(xml_file):

    tree = ET.parse(xml_file)
    root = tree.getroot()

    countries = []
    states = []
    cities = []

    for facility in root.findall(".//location/facility"):
        country = facility.findtext(".//country")
        city = facility.findtext(".//city")
        state = facility.findtext(".//state")
        if country:
            countries.append(country)
        if city:
            cities.append(city)
        if state:
            states.append(state)

    countries = list(set(countries))
    states = list(set(states))
    cities = list(set(cities))

    return countries, states, cities

def xmlfile2age(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    min_age_elem = root.find('.//minimum_age')
    max_age_elem = root.find('.//maximum_age')

    min_age = min_age_elem.text if (
        min_age_elem is not None and min_age_elem != "N/A") else ''
    max_age = max_age_elem.text if (
        max_age_elem is not None and max_age_elem != "N/A") else ''

    # min_age = parse_age(min_age)
    # max_age = parse_age(max_age)

    return min_age, max_age


def get_features():

    age_dict = {}
    location_dict = {}

    # 478504 lines
    with open(f"{XML_FOLDER}/trials/all_xml.txt", "r", encoding="UTF-8") as file:
        for xml_path in tqdm(file):
            xml_path = f"{xml_path.strip()}"

            # NCT00000150 <- raw_data/NCT0000xxxx/NCT00000150.xml
            nct_id = re.search(r"/([^/]+)\.xml$", xml_path).group(1)

            min_age, max_age = xmlfile2age(xml_path)
            countries, states, cities = xmlfile2str(xml_path)

            location_dict[nct_id] = {
                "countries": countries, "states": states, "cities": cities}

            # print(min_age, max_age)

            min_age = parse_age(min_age)
            max_age = parse_age(max_age)

            if min_age != -1 and max_age != -1:
                span = max_age - min_age
            else:
                span = -1

            # print(min_age, max_age, span, "\n")

            age_dict[nct_id] = [min_age, max_age, span]

    print("age_dict_length:", len(age_dict))

    save_dict(age_dict, f'{PKL_FOLDER}/age_dict.pkl')

    print("location_dict_length:", len(location_dict))

    save_dict(location_dict, f'{PKL_FOLDER}/location_dict.pkl')

    return None


if __name__ == "__main__":
    get_features()

