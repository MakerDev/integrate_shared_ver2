#!/usr/bin/env python3

import xml.etree.ElementTree as ET

xml_path = '/home/honeynaps/data/HN_DATA_RWA&BR/RWA/EBX/KSL-230515R6_M-70-OV-MI.xml'

tree = ET.parse(xml_path)
root = tree.getroot()

# Check metadata
recording_start_elem = root.find('recording_start_time')
recording_duration_elem = root.find('recording_duration')

print(f"recording_start element: {recording_start_elem}")
print(f"recording_start text: {recording_start_elem.text if recording_start_elem is not None else 'None'}")
print(f"recording_duration element: {recording_duration_elem}")
print(f"recording_duration text: {recording_duration_elem.text if recording_duration_elem is not None else 'None'}")

# Check first few annotations
for i, annotation in enumerate(root.findall('annotation')[:3]):
    print(f"\nAnnotation {i+1}:")
    for field in ['onset', 'duration', 'description', 'location']:
        elem = annotation.find(field)
        print(f"  {field}: {elem.text if elem is not None else 'None'}")

# Check arousal events
arousal_count = 0
for annotation in root.findall('annotation'):
    desc_elem = annotation.find('description')
    if desc_elem is not None and desc_elem.text and 'AROUS' in desc_elem.text.upper():
        arousal_count += 1
        if arousal_count == 1:
            print(f"\nFirst arousal event:")
            for field in ['onset', 'duration', 'description', 'location']:
                elem = annotation.find(field)
                print(f"  {field}: {elem.text if elem is not None else 'None'}")

print(f"\nTotal arousal events found: {arousal_count}")