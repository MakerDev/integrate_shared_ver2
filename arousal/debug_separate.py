#!/usr/bin/env python3

import xml.etree.ElementTree as ET

xml_path = '/home/honeynaps/data/HN_DATA_RWA&BR/RWA/EBX/KSL-230515R6_M-70-OV-MI.xml'

# Parse the file using the function logic
tree = ET.parse(xml_path)
root = tree.getroot()

# Get recording metadata
recording_start = None
recording_duration = None

if root.find('recording_start_time') is not None:
    recording_start = root.find('recording_start_time').text
if root.find('recording_duration') is not None:
    recording_duration = root.find('recording_duration').text

print(f"Parsed metadata:")
print(f"  recording_start: {recording_start}")
print(f"  recording_duration: {recording_duration}")

# Find one arousal event
arousal_events = []
for annotation in root.findall('annotation'):
    description = None
    if annotation.find('description') is not None:
        description = annotation.find('description').text

    if description and 'AROUS' in description.upper():
        onset = None
        duration = None
        location = None

        if annotation.find('onset') is not None:
            onset = annotation.find('onset').text
        if annotation.find('duration') is not None:
            duration = annotation.find('duration').text
        if annotation.find('location') is not None:
            location = annotation.find('location').text

        event = {
            'onset': onset,
            'duration': duration,
            'description': description,
            'location': location
        }
        arousal_events.append(event)
        if len(arousal_events) >= 2:
            break

print(f"\nFirst arousal events:")
for i, event in enumerate(arousal_events):
    print(f"Event {i+1}:")
    for k, v in event.items():
        print(f"  {k}: {v}")

# Now create XML
metadata = {
    'recording_start_time': recording_start,
    'recording_duration': recording_duration
}

# Create new XML
new_root = ET.Element('annotationlist')

# Add metadata
start_elem = ET.SubElement(new_root, 'recording_start_time')
start_elem.text = metadata['recording_start_time'] if metadata['recording_start_time'] else ''

duration_elem = ET.SubElement(new_root, 'recording_duration')
duration_elem.text = metadata['recording_duration'] if metadata['recording_duration'] else ''

# Add events
for event in arousal_events:
    annotation = ET.SubElement(new_root, 'annotation')

    onset = ET.SubElement(annotation, 'onset')
    onset.text = event['onset'] if event['onset'] else ''

    duration = ET.SubElement(annotation, 'duration')
    duration.text = event['duration'] if event['duration'] else ''

    description = ET.SubElement(annotation, 'description')
    description.text = event['description'] if event['description'] else ''

    location = ET.SubElement(annotation, 'location')
    location.text = event['location'] if event['location'] else ''

# Save to test file
tree = ET.ElementTree(new_root)
tree.write('/home/honeynaps/data/shared/arousal/test_output.xml', encoding='UTF-8', xml_declaration=True)

print("\nSaved to test_output.xml")