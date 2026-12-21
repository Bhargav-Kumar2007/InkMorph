
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(
    r"D:\PROJECTS\InkMorph\data\raw\iam"
)


def inspect_folder(name, extensions):

    folder = ROOT / name

    print(f"\n{'=' * 50}")
    print(f"INSPECTING: {name}")
    print("=" * 50)

    if not folder.exists():
        print("Folder missing:", folder)
        return []

    files = []

    for ext in extensions:
        files.extend(folder.rglob(f"*{ext}"))

    print("Total files:", len(files))

    print("\nFirst 5 files:")

    for file in files[:5]:
        print(file.relative_to(folder))

    return files


# Inspect line images
images = inspect_folder(
    "lines",
    [".png"]
)

# Inspect XML metadata
xml_files = inspect_folder(
    "xml",
    [".xml"]
)

# Inspect ASCII metadata
text_files = inspect_folder(
    "ascii",
    [".txt"]
)


# Print an XML sample

if xml_files:

    print("\nXML SAMPLE")
    print("=" * 50)

    tree = ET.parse(xml_files[0])
    root = tree.getroot()

    print("Root tag:", root.tag)
    print("Root attributes:", root.attrib)

    for element in root.iter():

        if element.tag.lower().endswith("line"):

            print("Sample line tag:", element.tag)
            print("Sample line attributes:", element.attrib)
            break


# Print transcription samples

print("\nASCII TRANSCRIPTION SAMPLES")
print("=" * 50)

for file in text_files:

    if "line" in file.stem.lower():

        print("File:", file.name)

        with file.open(
            "r",
            encoding="utf-8",
            errors="replace"
        ) as f:

            for _ in range(5):
                line = f.readline()

                if not line:
                    break

                print(line.rstrip())

        break


print("\nDATASET INSPECTION COMPLETED")
