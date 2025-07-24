#!/bin/bash
# Script to download the perf CI HLOs from the JFrog artifactory.
# Usage examples:
# e.g download_hlo.sh --pipeline_id 28774102
# e.g download_hlo.sh --dir maxtext_gemma2-27b_maxtext-build_perf-infer__nodes-1_gpus-4_bs-150
# e.g download_hlo.sh --dir "*perf-infer*"
# Link to nightly pipelines: https://gitlab-master.nvidia.com/dl/dgx/jax/-/pipelines?page=1&scope=all&username=jinxiny

# Variables
JFROG_URL="https://urm.nvidia.com/artifactory"
REPO_NAME="sw-compiler-ml-xla-alpine"
ARTIFACTORY_TOKEN="eyJ2ZXIiOiIyIiwidHlwIjoiSldUIiwiYWxnIjoiUlMyNTYiLCJraWQiOiJnaFFOVjNKUHNRMURiRmdmRUZVQ0dtUVlIcGZ0VFdxZTVXODlBZDVpaFI0In0.eyJzdWIiOiJqZnJ0QDAxZHRqZ2U3d2JjYWJlMWpkY2cwNGMxZ25jL3VzZXJzL3N2Yy1jb21waWxlci1tbC14bGEtYWxwaW5lLWNpY2QiLCJzY3AiOiJtZW1iZXItb2YtZ3JvdXBzOnN2Yy1jb21waWxlci1tbC14bGEtYWxwaW5lLWNpY2QtZ3JvdXAiLCJhdWQiOiJqZnJ0QDAxZHRqZ2U3d2JjYWJlMWpkY2cwNGMxZ25jIiwiaXNzIjoiamZydEAwMWR0amdlN3diY2FiZTFqZGNnMDRjMWduYy91c2Vycy9ycGFsYW5pc3dhbXkiLCJpYXQiOjE3MjQ4ODIyNTgsImp0aSI6IjA5OGFhZDJjLTZiMjctNGE5OS1iMjU3LWQxZGUxMWY2OWE5YiJ9.XguvOWle7lY7lw3Ko53SiNfNKfjNG85fTG4-8DZwPXDPYdpc6YUUyhTtteeZ2rTR4F9ilqaE-UfU6XP1qhx0SCvJ_dPHfaaupfI97b6VQbQSOQIMgaGJU90BxdkaWH0rUnb_kze-us8loZsZzHlWfHMPhWvTvS5H8EL9o9AHinyqOAcX5O6PhbyGDzoDMMETbugoiKAfLcGlr-L6qLz6G2bjbicozarQItVqcsK4Q3WKiHKAltNzpveKyf8HGoE_gGPHZZHj-ntP20TCbIHAaeJfE8mUboEvw1FTnJRGW7J9r80TdVFfF4F2d3ZykGkHTt4hzoeu_baUxwfEwBrsag"
DIR=""
PIPELINE_ID=""
DOWNLOAD_DIR="./downloads"  # Directory to store downloaded files

# Argument parsing and validation
while [[ $# -gt 0 ]]; do
  case $1 in
    --dir)
      DIR="$2"
      shift 2
      ;;
    --pipeline_id)
      PIPELINE_ID="$2"
      shift 2
      ;;
    *)
      echo "Error: Unknown argument '$1'."
      print_usage
      exit 1
      ;;
  esac
done

download_files() {
    local SEARCH_PATTERN="$1"
    local IS_FOLDER="${2:-false}"

    echo "Search pattern: $SEARCH_PATTERN is_folder $IS_FOLDER"
    # Construct appropriate AQL query based on whether we're searching for files or folders
    if [[ "$IS_FOLDER" == "true" ]]; then
        # Check if pattern already contains wildcards
        if [[ "$SEARCH_PATTERN" == *"*"* ]]; then
            # Pattern already has wildcards, use as-is
            SEARCH_PATTERN="$SEARCH_PATTERN"
        else
            # No wildcards, treat as exact folder name
            SEARCH_PATTERN="*${SEARCH_PATTERN}*"
        fi
        AQL_QUERY='items.find({"repo": "'${REPO_NAME}'","$or" : [{"path": {"$match": "*'${SEARCH_PATTERN}'"}}, {"path": {"$match": "*'${SEARCH_PATTERN}'/*"}}, {"path": {"$match": "'${SEARCH_PATTERN}'/*"}}]}).include("repo", "path", "name")'
    else
        SEARCH_PATTERN="${SEARCH_PATTERN}.tar.gz"
        AQL_QUERY='items.find({"repo": "'${REPO_NAME}'","name": {"$match": "'${SEARCH_PATTERN}'"}}).include("repo", "path", "name")'
    fi

    # Execute the AQL query
    RESPONSE=$(curl -H "Authorization: Bearer $ARTIFACTORY_TOKEN" -X POST "${JFROG_URL}/api/search/aql" -H "Content-Type: text/plain" -d "${AQL_QUERY}")

    if [[ $(echo "$RESPONSE" | jq '.results | length') -eq 0 ]]; then
        echo "No matching files found for ${SEARCH_PATTERN}"
        return 1
    fi

    # Parse the JSON response and download each file
    echo "$RESPONSE" | jq -r '.results[] | .repo + "/" + .path + "/" + .name' | while read -r file_path; do
        # Construct the full URL for the file
        file_url="${JFROG_URL}/${file_path}"

        # Create target directory structure
        rel_path=${file_path#*/}  # Remove repo name from path
        target_dir="$DOWNLOAD_DIR/$rel_path"
        target_dir=${target_dir%/*}  # Remove filename
        mkdir -p "$target_dir"

        # Download the file
        echo "Downloading from $file_url..."
        curl -H "Authorization: Bearer $ARTIFACTORY_TOKEN" -o "${target_dir}/$(basename $file_path)" "$file_url"
    done
}
if [[ -z $DIR ]]; then
        download_files $PIPELINE_ID false
else
        download_files $DIR true
fi

