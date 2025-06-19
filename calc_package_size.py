import pkg_resources
import os

def get_package_size(dist):
    try:
        location = dist.location
        package_path = os.path.join(location, dist.project_name.replace("-", "_"))
        total_size = 0
        for dirpath, _, filenames in os.walk(package_path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if os.path.isfile(fp):
                    total_size += os.path.getsize(fp)
        return total_size
    except Exception:
        return 0

def human_readable_size(size_bytes):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"

# Gather packages and their sizes
packages = []
for dist in pkg_resources.working_set:
    size = get_package_size(dist)
    packages.append((dist.project_name, dist.version, size))

# Sort by size (descending)
packages.sort(key=lambda x: x[2], reverse=True)

# Print result
for name, version, size in packages:
    print(f"{name}=={version} - {human_readable_size(size)}")

