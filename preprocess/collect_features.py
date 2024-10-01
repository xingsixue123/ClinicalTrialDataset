from config import XML_FOLDER, PKL_FOLDER
import os
from datetime import datetime
from lxml import etree
import pickle
import re
from tqdm import tqdm
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
torch.set_num_threads(16)


def save_dict(data, file_path, append=False):
    mode = 'ab' if append else 'wb'
    with open(file_path, mode) as f:
        pickle.dump(data, f)


def load_dict(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def parse_age(age_text):
    if age_text == '' or age_text == 'N/A':
        return -1
    age = int(age_text.split()[0])
    return age


def xmlfile2loc(xml_file):
    tree = etree.parse(xml_file)
    root = tree.getroot()

    countries = []
    states = []
    cities = []

    for facility in root.xpath(".//location/facility"):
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
    tree = etree.parse(xml_file)
    root = tree.getroot()

    min_age_elem = root.find('.//minimum_age')
    max_age_elem = root.find('.//maximum_age')

    min_age = min_age_elem.text if (
        min_age_elem is not None and min_age_elem.text != "N/A") else ''
    max_age = max_age_elem.text if (
        max_age_elem is not None and max_age_elem.text != "N/A") else ''

    return min_age, max_age


def xmlfile2date(xml_file):
    tree = etree.parse(xml_file)
    root = tree.getroot()

    start_date = root.findtext('start_date', default='')
    completion_date = root.findtext('primary_completion_date', default='')
    if not completion_date:
        completion_date = root.findtext('completion_date', default='')

    return start_date, completion_date


def xmlfile2str(xml_file):
    tree = etree.parse(xml_file)
    root = tree.getroot()

    gender = root.findtext('.//gender', default='N/A')
    phase = root.findtext('.//phase', default='N/A')
    locations = [name.text for name in root.findall(
        ".//location/facility/name")]

    condition = root.findtext(".//condition", default='N/A')
    intervention_name = root.findtext(
        ".//intervention/intervention_name", default='N/A')
    intervention_type = root.findtext(
        ".//intervention/intervention_type", default='N/A')

    intervention = [intervention_type, intervention_name]

    return gender, phase, locations, condition, intervention


def xml2whystop(xml_file):
    tree = etree.parse(xml_file)
    root = tree.getroot()

    return root.findtext('why_stopped', default='').lower().strip()


def parse_date(date_str):
    try:
        output = datetime.strptime(date_str, "%B %d, %Y")
    except:
        output = datetime.strptime(date_str, "%B %Y")
    return output


def calculate_duration(start_date, completion_date):
    if start_date and completion_date:
        start_date = parse_date(start_date)
        completion_date = parse_date(completion_date)
        duration = (completion_date - start_date).days
    else:
        duration = -1
    return duration


def reset_pickle_files():
    for file_name in ['age_dict.pkl', 'location_dict.pkl', 'date_dict.pkl', 'str_dict.pkl', 'stop_reason_dict.pkl']:
        file_path = os.path.join(PKL_FOLDER, file_name)
        if os.path.exists(file_path):
            os.remove(file_path)


def get_features(batch_size=2048):
    age_dict = {}
    str_dict = {}
    date_dict = {}
    location_dict = {}
    whystop_dict = {}

    reset_pickle_files()

    with open(f"{XML_FOLDER}/trials/all_xml.txt", "r", encoding="UTF-8") as file:
        xml_paths = [line.strip() for line in file]

    for i, xml_path in tqdm(enumerate(xml_paths), total=len(xml_paths)):
        nct_id = re.search(r"/([^/]+)\.xml$", xml_path).group(1)

        min_age, max_age = xmlfile2age(xml_path)
        countries, states, cities = xmlfile2loc(xml_path)
        start_date, completion_date = xmlfile2date(xml_path)
        gender, phase, locations, condition, intervention = xmlfile2str(
            xml_path)
        whystop = xml2whystop(xml_path)

        str_dict[nct_id] = {
            "gender": gender,
            "phase": phase,
            "locations": locations,
            "condition": condition,
            "intervention": intervention
        }

        location_dict[nct_id] = {
            "countries": countries,
            "states": states,
            "cities": cities
        }

        duration = calculate_duration(
            start_date, completion_date) if start_date and completion_date else -1
        date_dict[nct_id] = [start_date, completion_date, duration]

        min_age = parse_age(min_age)
        max_age = parse_age(max_age)
        age_span = (max_age - min_age) if (min_age != -
                                           1 and max_age != -1) else -1

        age_dict[nct_id] = [min_age, max_age, age_span]
        whystop_dict[nct_id] = whystop

        if (i + 1) % batch_size == 0 or (i + 1) == len(xml_paths):
            save_dict(age_dict, f'{PKL_FOLDER}/age_dict.pkl', append=True)
            save_dict(location_dict,
                      f'{PKL_FOLDER}/location_dict.pkl', append=True)
            save_dict(date_dict, f'{PKL_FOLDER}/date_dict.pkl', append=True)
            save_dict(str_dict, f'{PKL_FOLDER}/str_dict.pkl', append=True)
            save_dict(whystop_dict,
                      f'{PKL_FOLDER}/stop_reason_dict.pkl', append=True)

            age_dict.clear()
            str_dict.clear()
            date_dict.clear()
            location_dict.clear()
            whystop_dict.clear()

    return None


if __name__ == "__main__":

    get_features()
