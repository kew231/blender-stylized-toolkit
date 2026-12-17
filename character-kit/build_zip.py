"""Build a clean installable Character Kit ZIP; no external dependencies."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
package = root / "character_kit"
output = root / "Character_Kit_0.11.1_RC.zip"
with ZipFile(output, "w", ZIP_DEFLATED) as archive:
    for path in sorted(package.glob("*.py")):
        archive.write(path, path.relative_to(root).as_posix())
    archive.write(root / "README.md", "character_kit/README_EN.md")
    archive.write(root / "README.ko.md", "character_kit/README_KO.md")
    archive.write(root / "TEST_REPORT.txt", "character_kit/TEST_REPORT.txt")
print(output)
