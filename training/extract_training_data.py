"""
Extract training data from JavaScript/TypeScript codebase
Generates instruction-response pairs for fine-tuning
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict
import argparse

def extract_js_ts_files(repo_path: str) -> List[str]:
    """Find all JS/TS files in the repository"""
    extensions = {'.js', '.jsx', '.ts', '.tsx'}
    files = []

    for root, dirs, filenames in os.walk(repo_path):
        # Skip common directories
        dirs[:] = [d for d in dirs if d not in {'node_modules', 'dist', 'build', '.git', 'coverage', '.next', 'out'}]

        for filename in filenames:
            if any(filename.endswith(ext) for ext in extensions):
                files.append(os.path.join(root, filename))

    return files

def extract_functions(content: str, filepath: str) -> List[Dict]:
    """Extract function definitions and create training examples"""
    examples = []

    # Pattern for functions (arrow functions, regular functions, methods)
    patterns = [
        # Regular functions
        r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\([^)]*\)\s*\{',
        # Arrow functions
        r'(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s+)?\([^)]*\)\s*=>\s*\{',
        # Class methods
        r'^\s*(?:async\s+)?(\w+)\s*\([^)]*\)\s*\{',
    ]

    lines = content.split('\n')

    for i, line in enumerate(lines):
        for pattern in patterns:
            match = re.search(pattern, line)
            if match:
                func_name = match.group(1)

                # Extract the full function body
                brace_count = 0
                func_lines = []
                started = False

                for j in range(i, min(i + 100, len(lines))):  # Look ahead max 100 lines
                    func_lines.append(lines[j])
                    brace_count += lines[j].count('{') - lines[j].count('}')

                    if '{' in lines[j]:
                        started = True

                    if started and brace_count == 0:
                        break

                func_body = '\n'.join(func_lines)

                # Skip very short or very long functions
                if len(func_body) < 50 or len(func_body) > 2000:
                    continue

                # Skip if it's mostly comments
                if func_body.count('//') > 5 or func_body.count('/*') > 2:
                    continue

                # Create instruction-response pair
                instruction = f"Write a {func_name} function"
                response = func_body.strip()

                examples.append({
                    "instruction": instruction,
                    "input": "",
                    "output": response
                })

    return examples

def extract_react_components(content: str, filepath: str) -> List[Dict]:
    """Extract React component definitions"""
    examples = []

    # Pattern for React components
    patterns = [
        r'(?:export\s+)?(?:default\s+)?(?:function|const)\s+([A-Z]\w+)\s*[=\(]',
    ]

    for pattern in patterns:
        matches = re.finditer(pattern, content)
        for match in matches:
            component_name = match.group(1)
            start_pos = match.start()

            # Try to extract the component
            lines = content[start_pos:].split('\n')
            brace_count = 0
            component_lines = []
            started = False

            for line in lines[:150]:  # Max 150 lines for a component
                component_lines.append(line)
                brace_count += line.count('{') - line.count('}')
                brace_count += line.count('(') - line.count(')')

                if '{' in line or '(' in line:
                    started = True

                if started and brace_count == 0 and (line.strip().endswith('}') or line.strip().endswith(';')):
                    break

            component_body = '\n'.join(component_lines)

            if len(component_body) < 100 or len(component_body) > 3000:
                continue

            if 'return' in component_body.lower() or 'jsx' in component_body.lower():
                examples.append({
                    "instruction": f"Create a React component called {component_name}",
                    "input": "",
                    "output": component_body.strip()
                })

    return examples

def extract_api_routes(content: str, filepath: str) -> List[Dict]:
    """Extract API route handlers"""
    examples = []

    # Common API patterns
    patterns = [
        r'app\.(get|post|put|delete|patch)\s*\([\'"]([^\'"]+)[\'"]',
        r'router\.(get|post|put|delete|patch)\s*\([\'"]([^\'"]+)[\'"]',
        r'export\s+(?:async\s+)?function\s+(GET|POST|PUT|DELETE|PATCH)',
    ]

    for pattern in patterns:
        matches = re.finditer(pattern, content, re.IGNORECASE)
        for match in matches:
            # Extract context around the match
            start = max(0, match.start() - 100)
            end = min(len(content), match.end() + 1000)
            context = content[start:end]

            if len(context) > 100:
                examples.append({
                    "instruction": f"Create an API endpoint handler",
                    "input": "",
                    "output": context.strip()
                })

    return examples

def create_training_dataset(repo_path: str, output_file: str, max_examples: int = 50000):
    """Create complete training dataset"""
    print(f"📂 Scanning repository: {repo_path}")

    if not os.path.exists(repo_path):
        print(f"❌ Error: Repository path does not exist: {repo_path}")
        return

    files = extract_js_ts_files(repo_path)
    print(f"📝 Found {len(files)} JS/TS files")

    if len(files) == 0:
        print("❌ No JS/TS files found. Check your repository path.")
        return

    all_examples = []

    for i, filepath in enumerate(files):
        if i % 100 == 0:
            print(f"Processing file {i}/{len(files)}... ({len(all_examples)} examples so far)")

        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # Extract different types of code
            all_examples.extend(extract_functions(content, filepath))
            all_examples.extend(extract_react_components(content, filepath))
            all_examples.extend(extract_api_routes(content, filepath))

            if len(all_examples) >= max_examples:
                break

        except Exception as e:
            if i % 100 == 0:  # Only print occasional errors
                print(f"⚠️  Error processing {filepath}: {e}")
            continue

    # Remove duplicates
    seen = set()
    unique_examples = []
    for ex in all_examples:
        key = ex['output'][:100]  # Use first 100 chars as key
        if key not in seen:
            seen.add(key)
            unique_examples.append(ex)

    unique_examples = unique_examples[:max_examples]

    # Save as JSON
    with open(output_file, 'w') as f:
        json.dump(unique_examples, f, indent=2)

    print(f"\n✅ Created training dataset: {output_file}")
    print(f"📊 Total examples: {len(unique_examples)}")
    print(f"📁 File size: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract training data from JS/TS codebase")
    parser.add_argument('repo_path', help='Path to your codebase')
    parser.add_argument('--output', default='training_data.json', help='Output JSON file')
    parser.add_argument('--max-examples', type=int, default=50000, help='Maximum number of examples')

    args = parser.parse_args()

    create_training_dataset(args.repo_path, args.output, args.max_examples)
