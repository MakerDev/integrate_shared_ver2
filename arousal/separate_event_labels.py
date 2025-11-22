#!/usr/bin/env python3

import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import argparse
from datetime import datetime

def parse_xml_events(xml_path):
    """Parse XML file and extract events by category"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get recording metadata
    recording_start = None
    recording_duration = None

    if root.find('recording_start_time') is not None:
        recording_start = root.find('recording_start_time').text
    if root.find('recording_duration') is not None:
        recording_duration = root.find('recording_duration').text

    # Initialize event categories
    events_by_category = {
        'arousal': [],
        'sleep': [],
        'brux_rwa': [],
        'unknown': []
    }

    # Process all annotations
    for annotation in root.findall('annotation'):
        onset = None
        duration = None
        description = None
        location = None

        if annotation.find('onset') is not None:
            onset = annotation.find('onset').text
        if annotation.find('duration') is not None:
            duration = annotation.find('duration').text
        if annotation.find('description') is not None:
            description = annotation.find('description').text
        if annotation.find('location') is not None:
            location = annotation.find('location').text

        event = {
            'onset': onset,
            'duration': duration,
            'description': description,
            'location': location
        }

        # Categorize events based on description
        if description:
            description_upper = description.upper()
            if 'AROUS' in description_upper:
                events_by_category['arousal'].append(event)
            elif 'SLEEP' in description_upper:
                events_by_category['sleep'].append(event)
            elif 'RWA' in description_upper or 'BRUX' in description_upper:
                events_by_category['brux_rwa'].append(event)
            else:
                events_by_category['unknown'].append(event)
        else:
            events_by_category['unknown'].append(event)

    return {
        'metadata': {
            'recording_start_time': recording_start,
            'recording_duration': recording_duration
        },
        'events': events_by_category
    }

def create_xml_from_events(events, metadata):
    """Create XML tree from events and metadata"""
    root = ET.Element('annotationlist')

    # Add metadata
    start_elem = ET.SubElement(root, 'recording_start_time')
    start_elem.text = metadata['recording_start_time'] if metadata['recording_start_time'] else ''

    duration_elem = ET.SubElement(root, 'recording_duration')
    duration_elem.text = metadata['recording_duration'] if metadata['recording_duration'] else ''

    # Add events
    for event in events:
        annotation = ET.SubElement(root, 'annotation')

        onset = ET.SubElement(annotation, 'onset')
        onset.text = event['onset'] if event['onset'] else ''

        duration = ET.SubElement(annotation, 'duration')
        duration.text = event['duration'] if event['duration'] else ''

        description = ET.SubElement(annotation, 'description')
        description.text = event['description'] if event['description'] else ''

        location = ET.SubElement(annotation, 'location')
        location.text = event['location'] if event['location'] else ''

    return ET.ElementTree(root)

def format_xml(elem, level=0):
    """Pretty print XML with proper indentation"""
    indent = "  "
    if level:
        elem.text = None
        elem.tail = f"\n{indent * level}"

    for child in elem:
        format_xml(child, level + 1)
        if child is elem[-1]:
            child.tail = f"\n{indent * (level - 1)}" if level else "\n"

    if not elem.text:
        if len(elem):
            elem.text = f"\n{indent * (level + 1)}"

def process_directory(input_dir, output_dir):
    """Process all XML files in directory and separate events"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Create output subdirectories
    categories = ['arousal', 'sleep', 'brux_rwa', 'unknown']
    for category in categories:
        (output_path / category).mkdir(parents=True, exist_ok=True)

    # Process all XML files
    xml_files = list(input_path.glob('*.xml'))

    print(f"Found {len(xml_files)} XML files to process")

    stats = defaultdict(lambda: defaultdict(int))

    for xml_file in xml_files:
        print(f"Processing: {xml_file.name}")

        try:
            # Parse the XML file
            parsed_data = parse_xml_events(xml_file)
            metadata = parsed_data['metadata']
            events = parsed_data['events']

            # Save separated events to different files
            for category, event_list in events.items():
                if event_list:  # Only create file if there are events
                    output_file = output_path / category / xml_file.name
                    tree = create_xml_from_events(event_list, metadata)

                    # Format the XML
                    format_xml(tree.getroot())

                    # Write with proper XML declaration
                    tree.write(output_file, encoding='UTF-8', xml_declaration=True)

                    stats[xml_file.name][category] = len(event_list)
                    print(f"  - {category}: {len(event_list)} events")

        except Exception as e:
            print(f"  ERROR processing {xml_file.name}: {str(e)}")

    # Print summary statistics
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)

    total_by_category = defaultdict(int)
    for file_name, categories in stats.items():
        for category, count in categories.items():
            total_by_category[category] += count

    print("\nTotal events by category:")
    for category in ['arousal', 'sleep', 'brux_rwa', 'unknown']:
        print(f"  {category}: {total_by_category[category]}")

    print(f"\nProcessed {len(stats)} files successfully")

    return stats

def main():
    parser = argparse.ArgumentParser(description='Separate mixed event labels from XML files')
    parser.add_argument('--input-dir', '-i', type=str,
                       default='/home/honeynaps/data/HN_DATA_RWA&BR',
                       help='Input directory containing EBX folders')
    parser.add_argument('--output-dir', '-o', type=str,
                       default='/home/honeynaps/data/shared/arousal/separated_events',
                       help='Output directory for separated event files')
    parser.add_argument('--subdirs', '-s', nargs='+',
                       default=['RWA/EBX', 'BRUX/EBX'],
                       help='Subdirectories to process')

    args = parser.parse_args()

    input_base = Path(args.input_dir)
    output_base = Path(args.output_dir)

    print(f"Starting event separation")
    print(f"Input base directory: {input_base}")
    print(f"Output base directory: {output_base}")
    print(f"Subdirectories to process: {args.subdirs}")
    print()

    # Process each subdirectory
    for subdir in args.subdirs:
        input_path = input_base / subdir
        output_path = output_base / subdir.replace('/', '_')

        if input_path.exists():
            print(f"\nProcessing: {input_path}")
            print(f"Output to: {output_path}")
            print("-" * 50)
            process_directory(input_path, output_path)
        else:
            print(f"\nWARNING: Directory not found: {input_path}")

    print("\nEvent separation completed!")

if __name__ == "__main__":
    main()