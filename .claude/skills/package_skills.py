#!/usr/bin/env python3
"""Simple skill packager without emoji characters for Windows compatibility."""

import zipfile
import re
from pathlib import Path


def validate_skill(skill_path: Path) -> tuple[bool, str]:
    """Validate a skill directory."""
    skill_md = skill_path / "SKILL.md"

    if not skill_md.exists():
        return False, "SKILL.md not found"

    content = skill_md.read_text(encoding="utf-8")

    # Check frontmatter
    if not content.startswith("---"):
        return False, "SKILL.md must start with YAML frontmatter (---)"

    # Find end of frontmatter
    second_dash = content.find("---", 3)
    if second_dash == -1:
        return False, "SKILL.md frontmatter not closed (missing ---)"

    frontmatter = content[3:second_dash].strip()

    # Check required fields
    if "name:" not in frontmatter:
        return False, "Missing 'name' field in frontmatter"
    if "description:" not in frontmatter:
        return False, "Missing 'description' field in frontmatter"

    # Extract and validate name
    name_match = re.search(r"^name:\s*(.+)$", frontmatter, re.MULTILINE)
    if name_match:
        name = name_match.group(1).strip()
        if name != skill_path.name:
            return False, f"Skill name '{name}' does not match directory name '{skill_path.name}'"

    return True, "Validation passed"


def package_skill(skill_path: Path, output_dir: Path) -> Path | None:
    """Package a skill into a .skill file."""
    print(f"Packaging: {skill_path.name}")

    # Validate
    valid, message = validate_skill(skill_path)
    if not valid:
        print(f"  ERROR: {message}")
        return None

    print(f"  Validated: {message}")

    # Create zip
    output_file = output_dir / f"{skill_path.name}.skill"

    with zipfile.ZipFile(output_file, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in skill_path.rglob('*'):
            if file_path.is_file():
                arcname = file_path.relative_to(skill_path.parent)
                zipf.write(file_path, arcname)
                print(f"  Added: {arcname}")

    print(f"  Created: {output_file}")
    return output_file


def main():
    skills_dir = Path(__file__).parent
    output_dir = skills_dir

    skill_names = [
        "add-module",
        "run-experiment",
        "analyze-results",
        "debug-training",
        "hparams-search",
    ]

    print("=" * 50)
    print("PACKAGING SKILLS")
    print("=" * 50)

    packaged = []
    failed = []

    for name in skill_names:
        skill_path = skills_dir / name
        if skill_path.exists():
            result = package_skill(skill_path, output_dir)
            if result:
                packaged.append(name)
            else:
                failed.append(name)
        else:
            print(f"Skill not found: {name}")
            failed.append(name)
        print()

    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Packaged: {len(packaged)}")
    for name in packaged:
        print(f"  - {name}.skill")

    if failed:
        print(f"Failed: {len(failed)}")
        for name in failed:
            print(f"  - {name}")

    return len(failed) == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
