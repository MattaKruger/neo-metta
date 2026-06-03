# metta task runner for schema generation and validation

# Generate the JSON schema from the single source of truth (features.yaml)
schema:
    python generate_schema.py

# Validate profiles against the generated schema
validate: schema
    check-jsonschema --schemafile schema.json profiles.yaml

# Install required tools using uv
bootstrap:
    uv pip install check-jsonschema pyyaml
