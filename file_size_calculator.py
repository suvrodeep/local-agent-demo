import os
import json
import re
import argparse


def get_human_readable_size(size_bytes):
    """Converts bytes to a human-readable string (MB, GB, etc.)"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} PB"


def parse_size_input(user_input):
    """Parses flexible input strings into bytes."""
    user_input = user_input.lower().strip()

    # Handle text-based logic
    if "very large" in user_input: return 1024 ** 3  # 1 GB
    if "large" in user_input: return 500 * 1024 ** 2  # 500 MB
    if "extra large" in user_input: return 1024 ** 3  # 1 GB
    if "super large" in user_input: return 20 * 1024 ** 3  # 20 GB

    # Handle numeric inputs (e.g., "10 GB", "500 MB")
    match = re.match(r"(\d+\.?\d*)\s*([kmgt]b)", user_input)
    if match:
        number = float(match.group(1))
        unit = match.group(2)
        mapping = {'k': 1024, 'm': 1024 ** 2, 'g': 1024 ** 3, 't': 1024 ** 4}
        # Check if user typed 'mb' or 'm'
        multiplier = mapping[unit[0]]
        return number * multiplier

    raise ValueError("Invalid size format. Use e.g., '10 GB', '500 MB', or 'large files'.")


def find_files(root_dir, threshold_bytes):
    matches = []
    scanned_count = 0  # <--- 1. Initialize counter

    def walk_dir(path):
        nonlocal scanned_count  # <--- 2. Allow the inner function to update this variable
        try:
            with os.scandir(path) as it:
                for entry in it:
                    if entry.is_file():
                        scanned_count += 1  # <--- 3. Increment every time a file is hit
                        try:
                            file_size = entry.stat().st_size
                            if file_size > threshold_bytes:
                                matches.append({
                                    "file name": entry.name,
                                    "file path": entry.path,
                                    "size": file_size,
                                    "human readable size": get_human_readable_size(file_size)
                                })
                        except (PermissionError, OSError):
                            continue
                    elif entry.is_dir():
                        walk_dir(entry.path)
        except (PermissionError, OSError):
            pass

    walk_dir(root_dir)
    return matches, scanned_count  # <--- 4. Return both the matches and the count



def main():
    parser = argparse.ArgumentParser(description="Find large files in a directory.")
    parser.add_argument("path", help="The root directory to search")
    args = parser.parse_args()

    if not os.path.isdir(args.path):
        print(f"Error: {args.path} is not a valid directory.")
        return

    print("\n--- File Size Filter Menu ---")
    print("1. Custom Size (e.g., '10 GB', '500 MB', '1024 KB')")
    print("2. 'large files' (> 500 MB)")
    print("3. 'very large files' (> 1 GB)")
    print("4. 'extra large files' (> 1 GB)")
    print("5. 'super large files' (> 20 GB)")

    choice = input("\nSelect an option (number or custom string): ")

    try:
        if choice in ['1', '2', '3', '4', '5']:
            mapping = {'1': 'custom', '2': '500 MB', '3': '1 GB', '4': '1 GB', '5': '20 GB'}
            user_input = mapping[choice] if choice != '1' else input("Enter size (e.g. 10 GB): ")
        else:
            user_input = choice

        threshold = parse_size_input(user_input)

        print(f"\nScanning {args.path}... (This may take a while for 1TB+ structures)")
        results, total_scanned = find_files(args.path, threshold)

        output_path = os.path.join(args.path, "manifest.json")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nSuccess! Scanned {total_scanned} files.")
        print(f"Found {len(results)} files matching your criteria.")
        print(f"Manifest saved to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
