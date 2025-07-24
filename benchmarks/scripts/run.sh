#!/bin/bash

# Constants 
ARTIFACTORY_TOKEN="eyJ2ZXIiOiIyIiwidHlwIjoiSldUIiwiYWxnIjoiUlMyNTYiLCJraWQiOiJnaFFOVjNKUHNRMURiRmdmRUZVQ0dtUVlIcGZ0VFdxZTVXODlBZDVpaFI0In0.eyJzdWIiOiJqZnJ0QDAxZHRqZ2U3d2JjYWJlMWpkY2cwNGMxZ25jL3VzZXJzL3N2Yy1jb21waWxlci1tbC14bGEtYWxwaW5lLWNpY2QiLCJzY3AiOiJtZW1iZXItb2YtZ3JvdXBzOnN2Yy1jb21waWxlci1tbC14bGEtYWxwaW5lLWNpY2QtZ3JvdXAiLCJhdWQiOiJqZnJ0QDAxZHRqZ2U3d2JjYWJlMWpkY2cwNGMxZ25jIiwiaXNzIjoiamZydEAwMWR0amdlN3diY2FiZTFqZGNnMDRjMWduYy91c2Vycy9ycGFsYW5pc3dhbXkiLCJpYXQiOjE3MjQ4ODIyNTgsImp0aSI6IjA5OGFhZDJjLTZiMjctNGE5OS1iMjU3LWQxZGUxMWY2OWE5YiJ9.XguvOWle7lY7lw3Ko53SiNfNKfjNG85fTG4-8DZwPXDPYdpc6YUUyhTtteeZ2rTR4F9ilqaE-UfU6XP1qhx0SCvJ_dPHfaaupfI97b6VQbQSOQIMgaGJU90BxdkaWH0rUnb_kze-us8loZsZzHlWfHMPhWvTvS5H8EL9o9AHinyqOAcX5O6PhbyGDzoDMMETbugoiKAfLcGlr-L6qLz6G2bjbicozarQItVqcsK4Q3WKiHKAltNzpveKyf8HGoE_gGPHZZHj-ntP20TCbIHAaeJfE8mUboEvw1FTnJRGW7J9r80TdVFfF4F2d3ZykGkHTt4hzoeu_baUxwfEwBrsag"
DEFAULT_IMAGE="gitlab-master.nvidia.com:5005/dl/dgx/jax:maxtext"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
declare -A TAG_TO_FILE_MAP  # Global associative array to store file->tag mappings
declare -A FILES_TO_TAG_MAP # Global associative array to store tag->files mappings



#######################################
# Print usage information for the script
# Arguments:
#   None
# Returns:
#   None
#######################################
print_usage() {
    echo "[INFO:] Usage: $0 [--hlo --tags <tag1 tag2 tag3, ...> [--list_files] | --hlo <hlo_file_path> | --model <model_script_path> [--model_script_args \"<args>\"] --config <numberNnumberG>] [--cluster_platform <a100|h100|b200>] [--container_image <image>] [--upload]"
}

#######################################
# Format container image name based on run type
# Arguments:
#   $1 - container_image: The container image name
#   $2 - cluster_platform: The cluster platform to use
# Returns:
#   Formatted container image name
#######################################
format_container_image() {
    local container_image="$1"
    local cluster_platform="$2"

    # If the container image is not local container image
    # Split the image at the first '/' to get the registry part
    if [[ "$container_image" == *".com"* && "$container_image" == *"/"* ]]; then
        local registry="${container_image%%/*}"
        local remainder="${container_image#*/}"

        if [[ -z "$cluster_platform" ]]; then
            # For local run, replace # with :5005 if present
            if [[ "$registry" == *"#"* ]]; then
                registry="${registry//#/:5005}"
            fi
        else
            # For cluster runs, remove both :5005 and # from registry
            registry="${registry//:5005/}"
            registry="${registry//#/}"
        fi
        echo "${registry}/${remainder}"
    else
        echo "$container_image"
    fi
}

#######################################
# Validate command line arguments
# Arguments:
#   $1 - cluster_platform: The cluster platform to use
#   $2 - config: Configuration string
#   $3 - container_image: Container image name
#   $4 - hlo_file: HLO file path
#   $5 - model_script: Model script path
#   $6 - tags_str: Tags string
#   $7 - is_hlo: Whether this is an HLO execution
#   $8 - is_model: Whether this is a model execution
# Returns:
#   0 if validation succeeds, 1 otherwise
#######################################
validate_args() {
    local cluster_platform="$1"
    local config="$2"
    local container_image="$3"
    local hlo_file="$4"      
    local model_script="$5"  
    local tags_str="$6"
    local is_hlo="$7"        
    local is_model="$8"  
    local list_files="$9"    

    eval "local tags=(${tags_str})"

    # Check if either --hlo or --model is specified, but not both
    if [[ "$is_hlo" == "1" && "$is_model" == "1" ]]; then
        echo "[ERROR:] Cannot specify both --hlo and --model"
        print_usage
        return 1
    fi

    if [[ "$is_hlo" != "1" && "$is_model" != "1" ]]; then
        echo "[ERROR:] Must specify either --hlo or --model"
        print_usage
        return 1
    fi

    # Set default container image if not provided
    if [[ -z "$container_image" ]]; then
        echo "[INFO:] Using the default container image $DEFAULT_IMAGE. Use --container_image to specify another."
        container_image=$DEFAULT_IMAGE
        export CONTAINER_IMAGE="$DEFAULT_IMAGE"
    fi

    # Format container image name
    local formatted_image
    formatted_image=$(format_container_image "$container_image" "$cluster_platform")
    if [[ "$formatted_image" != "$container_image" ]]; then
        echo "[INFO:] formatted container image: $formatted_image " 
        export CONTAINER_IMAGE="$formatted_image"
    fi

    # Validate --list_files requirements
    if [[ "$list_files" == "1" ]]; then
        if [[ "$is_model" == "1" ]]; then
            echo "[ERROR:] --list_files cannot be used with --model"
            print_usage
            return 1
        fi
        if [[ "$is_hlo" != "1" ]]; then
            echo "[ERROR:] --list_files requires --hlo"
            print_usage
            return 1
        fi
        if [[ ${#tags[@]} -eq 0 ]]; then
            echo "[ERROR:] --list_files requires --tags"
            print_usage
            return 1
        fi                    
    fi
    # Validate cluster platform for non-local runs
    if [[ "$cluster_platform" ]]; then
        if [[ -z "$cluster_platform" ]]; then
            echo "[ERROR:] --cluster_platform argument is missing when trying to execute on cluster."
            print_usage
            return 1
        fi
        
        if [[ "$cluster_platform" != "a100" && "$cluster_platform" != "h100" && "$cluster_platform" != "b200" ]]; then
            echo "[ERROR:] Invalid cluster_platform value '$cluster_platform'"
            return 1
        fi
    fi

    # Validate HLO execution requirements
    if [[ "$is_hlo" == "1" ]]; then
        if [[ -z "$hlo_file" && ! ${#tags[@]} -gt 0 ]]; then
            echo "[ERROR:] Must specify either --tags or provide a file path with --hlo"
            return 1
        fi

        if [[ -n "$hlo_file" && ! -f "$hlo_file" ]]; then
            echo "[ERROR:] HLO file not found: $hlo_file"
            return 1
        fi

        # Validate tags if provided
        if [[ ${#tags[@]} -gt 0 ]]; then
            local tags_file="$SCRIPT_DIR/../tags.yaml"

            if [[ ! -f "$tags_file" ]]; then
                echo "[ERROR:] tags.yaml not found in script directory: $SCRIPT_DIR"
                return 1
            fi

            for tag in "${tags[@]}"; do
                if ! parse_yaml_and_check_tag "$tags_file" "$tag"; then
                    echo "[ERROR:] Tag '$tag' not found in tags.yaml"
                    echo "[INFO:] Available tags:"
                    yq eval '.tags[]' "$tags_file"
                    return 1
                fi
            done
        fi
    fi

    # Validate model execution requirements
    if [[ "$is_model" == "1" ]]; then
        if [[ -z "$model_script" ]]; then
            echo "[ERROR:] Must provide a script path with --model"
            print_usage
            return 1
        fi

        if [[ ! -f "$model_script" ]]; then
            echo "[ERROR:] Model script not found: $model_script"
            return 1
        fi

        if [[ ${#tags[@]} -gt 0 ]]; then
            echo "[ERROR:] --tags is not supported with --model execution mode."
            print_usage
            return 1
        fi

        if [[ -z "$config" ]]; then
            echo "[ERROR:] --config argument is required for model execution"
            print_usage
            return 1
        fi

        if [[ -n "$config" && ! "$config" =~ ^[0-9]+N[0-9]+G$ ]]; then
            echo "[ERROR:] Invalid config format '$config'"
            return 1
        fi
    fi

    return 0
}

#######################################
# Setup directory structure for execution
# Arguments:
#   $1 - timestamp: Current timestamp
#   $2 - is_hlo: Whether this is an HLO execution
#   $3 - hlo_files_str: String representation of HLO files array
#   $4 - xla_flags_files_str: String representation of XLA flags files array
#   $5 - model_script: Model script path
# Returns:
#   Space-separated list of created run directories
#######################################
setup_directories() {
    local timestamp="$1"
    local is_hlo="$2"
    local hlo_files_str="$3"
    local xla_flags_files_str="$4"
    local model_script="$5"
    local base_run_dir="temp_run_${timestamp}"
    local run_dirs=()

    if [[ "$is_hlo" == "1" ]]; then
        # Convert string representations back to arrays
        eval "local hlo_files=(${hlo_files_str})"
        eval "local xla_flags_files=(${xla_flags_files_str})"

        # For each HLO file, create a separate directory
        for ((i=0; i<${#hlo_files[@]}; i++)); do
            local hlo_file="${hlo_files[$i]}"
            local xla_flags_file="${xla_flags_files[$i]}"
            local run_dir="${base_run_dir}_${i}"
            
            # Create directory structure
            mkdir -p "$run_dir"/{logs,hlo,scripts,output} || return 1
            cp -rf $SCRIPT_DIR "$run_dir" || return 1
            
            # Create output directory for HLO execution
            mkdir -p "$run_dir/output/"
            cp "$xla_flags_file" "$hlo_file" "$run_dir/hlo"
            
            run_dirs+=("$run_dir")
        done
    else
        # For model execution, create single directory
        mkdir -p "$base_run_dir"/{logs,hlo,scripts,output} || return 1
        cp -rf $SCRIPT_DIR "$base_run_dir" || return 1
        cp "$model_script" "$base_run_dir/scripts"
        chmod -R 775 "$base_run_dir/scripts/$(basename $model_script)"
        run_dirs+=("$base_run_dir")
    fi

    # Return array of run directories
    echo "${run_dirs[@]}"
}

#######################################
# Setup cluster configuration based on platform
# Arguments:
#   $1 - cluster_platform: The cluster platform to use
# Returns:
#   Space-separated string containing host, base dir, account, and remote user
#######################################
setup_cluster_config() {
    local cluster_platform="$1"
    local remote_user="$(whoami)"
    local cluster_info=()

    case "$cluster_platform" in
        "h100")
            cluster_info=("login-eos.nvidia.com" "/project/coreai_dlcompiler_ci" "coreai_dlcompiler_ci" "$remote_user")
            ;;
        "b200")
            cluster_info=("login-prenyx01.a51.clusters.nvidia.com" "/project/coreai_dlcompiler_ci" "coreai_dlcompiler_ci" "${remote_user}-mfa")
            ;;
         "a100")
             cluster_info=("draco-oci-login-02.draco-oci-iad.nvidia.com" "/home/${remote_user}" "coreai_dlcompiler_ci" "${remote_user}")
            ;;
        *)
            echo "Cluster platform $cluster_platform not supported."
            return 1
            ;;
    esac

    echo "${cluster_info[@]}"
}

#######################################
# Setup SSH connection to remote host
# Arguments:
#   $1 - remote_user: Remote username
#   $2 - remote_host: Remote host address
#   $3 - timestamp: Current timestamp
# Returns:
#   Path to SSH master socket
#######################################
setup_ssh_connection() {
    local remote_user="$1"
    local remote_host="$2"
    local timestamp="$3"

    # Create a shorter socket path by hashing both hostname and timestamp
    local host_hash=$(echo "$remote_host" | md5sum | cut -c1-6)
    local time_hash=$(echo "$timestamp" | md5sum | cut -c1-6)
    local master_socket="$HOME/.ssh/m_${time_hash}_${host_hash}"

    ssh -M -S "$master_socket" -fnN "$remote_user@$remote_host"
    if [[ $? -ne 0 ]]; then
        echo "Failed to create SSH master connection"
        return 1
    fi

    echo "$master_socket"
}

#######################################
# Cleanup SSH connection
# Arguments:
#   $1 - master_socket: Path to SSH master socket
#   $2 - remote_user: Remote username
#   $3 - remote_host: Remote host address
# Returns:
#   None
#######################################
cleanup_ssh() {
    local master_socket="$1"
    local remote_user="$2"
    local remote_host="$3"

    if [[ -n "$master_socket" && -S "$master_socket" ]]; then
        echo "Cleaning up SSH connection..."
        ssh -S "$master_socket" -O exit "$remote_user@$remote_host"
    fi
}

#######################################
# Check if yq tool is installed
# Arguments:
#   None
# Returns:
#   0 if yq is installed, 1 otherwise
#######################################
check_yq_installation() {
    if ! yq eval &> /dev/null; then
        echo "[ERROR:] yq is not installed or too old. Please install/update yq first."
        echo "[INFO:] Example methods:"
        echo "[INFO:]  - wget https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64 -O ~/.local/bin/yq && chmod +x ~/.local/bin/yq"
        echo "[INFO:]  - snap / brew install yq"
        echo "[INFO:] Versions available in apt are typically too old."
        return 1
    fi
    return 0
}

#######################################
# Parse YAML file and check if tag exists
# Arguments:
#   $1 - yaml_file: Path to YAML file
#   $2 - search_tag: Tag to search for
# Returns:
#   0 if tag exists, 1 otherwise
#######################################
parse_yaml_and_check_tag() {
    local yaml_file="$1"
    local search_tag="$2"
    
    # Use yq to get all matching tags and check if any exist
    local found_tags
    found_tags=$(yq eval ".tags[] | select(. == \"$search_tag\")" "$yaml_file")
    
    [[ -n "$found_tags" ]] && return 0
    return 1
}

#######################################
# Find HLO files by tag in the specified directory
# Arguments:
#   $1 - search_tag: Tag to search for
#   $2 - hlo_dir: Directory to search in
#   $3 - cluster_platform: to check if this is local run or not.
#   $4 - config: User-provided config to filter by.
# Returns:
#   Prints arrays of HLO files, XLA flags files, and configs
#   Returns 0 if files found, 1 otherwise
#######################################
find_hlo_by_tag() {
    local search_tag="$1"
    local hlo_dir="$2"
    local cluster_platform="$3"
    local user_config="$4"
    local list_files="$5"
    local hlo_files=()
    local xla_flags_files=()
    local configs=()
    local found=0

    # Find all directories containing HLO files and tags.yaml files
    while IFS= read -r -d '' dir; do
        if [ -f "$dir/tags.yaml" ]; then
            # Check if the tag exists in the tags.yaml file
            if parse_yaml_and_check_tag "$dir/tags.yaml" "$search_tag"; then
                # Find the HLO files in this directory
                local hlo_files_in_dir=()
                while IFS= read -r hlo_file; do
                    hlo_files_in_dir+=("$hlo_file")
                done < <(find "$dir" -name "*.hlo.txt" -o -name "*.hlo" -o -name "*.before_optimizations.txt" -type f)

                local xla_flags_file=$(find "$dir" -name "xla_flags.txt" -type f)

                # Check if xla_flags.txt file was found
                if [[ -z "$xla_flags_file" ]]; then
                    printf "[ERROR:] No xla_flags.txt file found in directory: $dir" >&2
                    printf "[ERROR:] Each HLO directory must contain an xla_flags.txt file for execution" >&2
                    return 1
                fi

                # Get config from tags.yaml
                local config
                config=$(yq eval ".config // \"\"" "$dir/tags.yaml" 2>/dev/null)
 
                # check if user has provided the config then get hlo files only for that.
                if [[ -n $config && -n $user_config && "$config" != "$user_config" ]]; then
                    continue
                fi

                # Only fetch hlo files with config 1N* for local run
                if [[ -z $list_files && -z $cluster_platform && -n "$config" ]]; then
                    #Extract no. of nodes
                    local nodes=$(echo "$config" | cut -d'N' -f1)
                    if [[ "$nodes" != "1" ]]; then
                        continue
                    fi
                fi

                if [ ${#hlo_files_in_dir[@]} -gt 0 ]; then
                    # For each HLO file found, add it with the same XLA flags and config
                    for hlo_file in "${hlo_files_in_dir[@]}"; do
                        hlo_files+=("$hlo_file")
                        xla_flags_files+=("$xla_flags_file")
                        configs+=("$config")
                    done
                    found=1                
                else
                    printf "[WARNING:] No HLO file found in $dir\n" >&2
                fi
            fi
        fi
    done < <(find $hlo_dir -type d -print0)

    if [ $found -eq 0 ]; then
        echo "No HLO files found with tag: $search_tag"
        if [[ -n "$user_config" ]]; then
            printf "[WARNING:] Note: Also filtered by config=$user_config\n" >&2
        fi
        printf "[WARNING:] Make sure each HLO directory has a tags.yaml file with proper YAML format\n" >&2
        return 1
    fi

    # Return arrays in a format that can be safely parsed
    printf "%s\n" "BEGIN_HLO_FILES"
    printf "%s\n" "${hlo_files[@]}"
    printf "%s\n" "BEGIN_XLA_FLAGS_FILES"
    printf "%s\n" "${xla_flags_files[@]}"
    printf "%s\n" "BEGIN_CONFIGS"
    printf "%s\n" "${configs[@]}"
    return 0
}

#######################################
# Create SLURM script for job execution
# Arguments:
#   $1 - run_dir: Directory for the run
#   $2 - is_hlo: Whether this is an HLO execution
#   $3 - config: Configuration string
#   $4 - container_image: Container image name
#   $5 - remote_path: Remote path for execution
#   $6 - account: SLURM account
#   $7 - model_script: Model script path
#   $8 - model_script_args: Arguments for model script
#   $9 - hlo_file: HLO file path
#   ${10} - xla_flags_file: XLA flags file path
#   ${11} - cluster_platform: The cluster platform to use
# Returns:
#   0 if successful, 1 otherwise
#######################################
create_slurm_script() {
    local run_dir="$1"
    local is_hlo="$2"
    local config="$3"
    local container_image="$4"
    local remote_path="$5"
    local account="$6"
    local model_script="$7"
    local model_script_args="$8"
    local hlo_file="$9"
    local xla_flags_file="${10}"
    local cluster_platform="${11}"

    # Parse configuration
    local nodes=$(echo "$config" | cut -d'N' -f1)
    local gpus=$(echo "$config" | cut -d'N' -f2 | sed 's/G//')
    local job_name
    local srun_command

    # Configure job based on execution type
    if [[ "$is_hlo" == "1" ]]; then
        job_name="exec_hlo_bench"
        srun_command="srun --job-name $job_name --container-mounts=\"$remote_path/$run_dir/hlo:/hlo,$remote_path/$run_dir/logs:/logs,$remote_path/$run_dir/scripts:/scripts,$remote_path/$run_dir/output:/output\" --container-image="$container_image" --ntasks-per-node $gpus bash -c 'export XLA_FLAGS=\"$XLA_FLAGS\" && env > /output/.env && python3 /scripts/hlo_profile.py --hlo_dir /hlo --hlo_file /hlo/$(basename $hlo_file) --input_format=text --xla_flags_file /hlo/$(basename $xla_flags_file) --nsys_report_dir /output || exit 1'"
    else
        job_name="exec_model_dump_hlo"
        srun_command="srun --job-name $job_name --container-mounts=\"$remote_path/$run_dir/hlo:/hlo,$remote_path/$run_dir/logs:/logs,$remote_path/$run_dir/scripts:/scripts,$remote_path/$run_dir/output:/output\" --container-image="$container_image" --ntasks-per-node $gpus bash -c '/scripts/$(basename $model_script) $model_script_args || exit 1'"
    fi

    # Create SLURM script
    cat > "$run_dir/sbatch.sh" << EOF
#!/bin/bash
#SBATCH -A $account
#SBATCH --job-name "$account-$REMOTE_USER.$job_name"
#SBATCH --output $remote_path/$run_dir/logs/${config}_slurm.out
$(if [[ "$cluster_platform" != "a100" ]]; then echo "#SBATCH --partition batch"; fi)
#SBATCH --exclusive
#SBATCH --nodes $nodes
$(if [[ "$cluster_platform" == "a100" ]]; then echo "#SBATCH --gpus-per-node 8"; fi)
#SBATCH --parsable
#SBATCH --time 01:00:00

$srun_command
EOF

    return 0
}

#######################################
# Monitor SLURM job execution
# Arguments:
#   $1 - job_id: SLURM job ID
#   $2 - ssh_command: SSH command to execute on remote host
# Returns:
#   String containing job state and exit code
#######################################
monitor_slurm_job() {
    local job_id="$1"
    local ssh_command="$2"

    # Monitor job status
    while true; do
        local status=$($ssh_command "squeue --job $job_id --noheader --format %T")
        if [[ -z "$status" ]]; then
            break
        fi
        printf "[INFO:] Job %s status: %s\n" "$job_id" "$status" >&2
        sleep 10
    done

    # Get final job state and exit code
    local state=$($ssh_command "sacct -j $job_id --format=State --parsable2 --noheader |& head -n 1")
    local exitcode=$($ssh_command "sacct -j $job_id --format=exitcode --parsable2 --noheader | sort -r -u | head -1 | cut -f 1 -d\":\" | sed 's/ //g'")

    # Return the state and exitcode
    printf "%s:%s" "$state" "$exitcode"
}

#######################################
# Handle data transfer between local and remote machines
# Arguments:
#   $1 - direction: "to_remote" or "from_remote"
#   $2 - master_socket: SSH master socket path
#   $3 - remote_user: Remote username
#   $4 - remote_host: Remote host address
#   $5 - remote_path: Remote path
#   $6 - run_dir: Directory for the run
# Returns:
#   0 if successful, rsync exit code otherwise
#######################################
handle_data_transfer() {
    local direction="$1"
    local master_socket="$2"
    local remote_user="$3"
    local remote_host="$4"
    local remote_path="$5"
    local run_dir="$6"

    if [[ "$direction" == "to_remote" ]]; then
        rsync -avz -e "ssh -S $master_socket" "$run_dir" "$remote_user@$remote_host:$remote_path/"
    else
        rsync -avz -e "ssh -S $master_socket" "$remote_user@$remote_host:$remote_path/$run_dir/output/" "$run_dir/output/"
        rsync -avz -e "ssh -S $master_socket" "$remote_user@$remote_host:$remote_path/$run_dir/logs/" "$run_dir/logs/"
    fi

    return $?
}

#######################################
# Upload results to artifactory
# Arguments:
#   $1 - run_dir: Directory containing results
#   $2 - remote_user: Remote username
#   $3 - timestamp: Current timestamp
# Returns:
#   0 if successful, 1 otherwise
#######################################
upload_to_artifactory() {
    local run_dir="$1"
    local remote_user="$2"
    local timestamp="$3"

    # Check if any files exist in any subdirectory under run_dir
    if find "$run_dir" -type f -print -quit 2>/dev/null | grep -q .; then
        local tarfile_name="${timestamp}.tar.gz"
        local artifactory_url="https://urm.nvidia.com/artifactory/sw-compiler-ml-xla-alpine"
        local data_url="$artifactory_url/hlo_bench/$remote_user/$tarfile_name"

        # Create and upload tar archive
        tar -czf "$tarfile_name" "$run_dir" || return 1
        curl -H "Authorization: Bearer $ARTIFACTORY_TOKEN" -T "$tarfile_name" "$data_url" || return 1
        rm -f "$tarfile_name"
        
        echo "[INFO:] Data uploaded to: $data_url"
        return 0
    fi
    
    echo "[WARNING:] No files found in any subdirectory under $run_dir"
    return 1
}

#######################################
# Run container locally for execution
# Arguments:
#   $1 - run_dirs_str: String representation of run directories array
#   $2 - is_hlo: Whether this is an HLO execution
#   $3 - container_image: Container image name
#   $4 - model_script: Model script path
#   $5 - model_script_args: Arguments for model script
#   $6 - hlo_files_str: String representation of HLO files array
#   $7 - xla_flags_files_str: String representation of XLA flags files array
#   $8 - upload: Whether to upload results
#   $9 - timestamp: Current timestamp
# Returns:
#   None
#######################################
run_local_container() {
    local run_dirs_str="$1"
    local is_hlo="$2"
    local container_image="$3"
    local model_script="$4"
    local model_script_args="$5"
    local hlo_files_str="$6"
    local xla_flags_files_str="$7"
    local upload="$8"
    local timestamp="$9"

    # Convert string representations back to arrays
    eval "local run_dirs=(${run_dirs_str})"
    eval "local hlo_files=(${hlo_files_str})"
    eval "local xla_flags_files=(${xla_flags_files_str})"

    local result_dir="consolidated_output_${timestamp}"
    local results_file="execution_results_${timestamp}.txt"
    declare -A passed_jobs_map  # Map to store idx -> run_dir mapping for passed jobs
    declare -A failed_jobs_map  # Map to store idx -> run_dir mapping for failed jobs

    if [[ "$is_hlo" == "1" ]]; then
        echo "[INFO:] Running HLO executions sequentially..."
        echo -e "[INFO:] Execution Mode: Local\n" | tee -a "$results_file"
        echo -e "[INFO:] Execution Results Summary\n======================" | tee "$results_file"

        # Process each HLO file sequentially
        for ((i=0; i<${#hlo_files[@]}; i++)); do
            local run_dir="${run_dirs[$i]}"
            local hlo_file="${hlo_files[$i]}"
            local xla_flags_file="${xla_flags_files[$i]}"

            echo "[INFO:] Processing HLO file: $(basename "$hlo_file")"
            echo "[INFO:] Using run directory: $run_dir"

            # Prepare docker command
            local docker_command="docker run --rm --gpus all --network=host \
                --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
                -v $(pwd)/$run_dir/scripts:/scripts \
                -v $(pwd)/$run_dir/hlo:/hlo \
                -v $(pwd)/$run_dir/output:/output \
                -v $(pwd)/$run_dir/logs:/logs \
                -e XLA_FLAGS=\"$XLA_FLAGS\" \
                $container_image bash -c 'python3 /scripts/hlo_profile.py \
                    --hlo_dir /hlo \
                    --hlo_file /hlo/$(basename $hlo_file) \
                    --input_format=text \
                    --xla_flags_file /hlo/$(basename $xla_flags_file) \
                    --nsys_report_dir /output/ \
                    --local_run || exit 1'"

            echo "[INFO:] Executing container for $(basename "$hlo_file")..."
            eval $docker_command
            local result=$?

            if [[ $result -ne 0 ]]; then
                echo "[ERROR:] Execution failed for $(basename "$hlo_file") with exit code: $result"
                failed_jobs_map[$i]="$run_dir"
            else
                echo "[INFO:] Execution completed successfully for $(basename "$hlo_file")"
                passed_jobs_map[$i]="$run_dir"
            fi
        done

        # Print and save execution summary
        echo -e "\n[INFO:] Execution Summary:" | tee -a "$results_file"
        echo "[INFO:] Total Jobs: ${#hlo_files[@]}" | tee -a "$results_file"
        echo "[INFO:] Passed: ${#passed_jobs_map[@]}" | tee -a "$results_file"
        echo "[INFO:] Failed: ${#failed_jobs_map[@]}" | tee -a "$results_file"

        # Print detailed results for all jobs
        echo -e "\n[INFO:] Detailed Results:" | tee -a "$results_file"
        echo "===================" | tee -a "$results_file"
        for ((i=0; i<${#hlo_files[@]}; i++)); do
            local status="FAILED"
            local hlo_file="${hlo_files[$i]}"
            local run_dir="${failed_jobs_map[$i]:-${passed_jobs_map[$i]}}"
            [[ -n "${passed_jobs_map[$i]}" ]] && status="PASSED"
            
            echo -e "\nJob ID: ${i}" | tee -a "$results_file"
            echo "Status: $status" | tee -a "$results_file"
            echo "Run Directory: $run_dir" | tee -a "$results_file"
            echo "HLO File: ${hlo_files[$i]}" | tee -a "$results_file"
            echo "Config: ${CONFIGS[$i]}" | tee -a "$results_file"
            echo "Tag: ${TAG_TO_FILE_MAP[$hlo_file]}" | tee -a "$results_file"
        done

        # Print performance results for passed jobs
        echo -e "\nPerformance Results (Passed Jobs):" | tee -a "$results_file"
        echo "===============================" | tee -a "$results_file"
        for idx in "${!passed_jobs_map[@]}"; do
            local run_dir="${passed_jobs_map[$idx]}"
            local hlo_file="${hlo_files[$idx]}"
            local perf_file="$run_dir/output/perf_numbers.txt"
            local perf_number="N/A"
            [[ -f "$perf_file" ]] && perf_number=$(cat "$perf_file")
            
            echo -e "\nJob ID: local_${idx}" | tee -a "$results_file"
            echo "Run Directory: $run_dir" | tee -a "$results_file"
            echo "HLO File: $hlo_file" | tee -a "$results_file"
            echo "Config: ${CONFIGS[$idx]}" | tee -a "$results_file"
            echo "Tag: ${TAG_TO_FILE_MAP[$hlo_file]}" | tee -a "$results_file"
            echo -e "Performance: \n$perf_number" | tee -a "$results_file"
        done

        # Copy output from each run directory in the result dir.
        mkdir -p "$result_dir"
        for run_dir in "${run_dirs[@]}"; do
            local dest_dir="$result_dir/$run_dir"
            mkdir -p "$dest_dir"

            # Copy results file
            cp "$results_file" "$result_dir/"

            # Copy performance numbers if they exist
            if [[ -f "$run_dir/output/perf_numbers.txt" ]]; then
                cp "$run_dir/output/perf_numbers.txt" "$dest_dir/"
            fi
            
            # Copy report zip if it exists
            local report_zip=$(find "$run_dir/output" -name "*_0.zip" -type f)
            if [[ -n "$report_zip" ]]; then
                cp "$report_zip" "$dest_dir/"
            fi
        done
        
        echo -e "\nResults are available in $result_dir \n"

    else
        # For model execution, use the first run directory
        local run_dir="${run_dirs[0]}"
        model_script_args="${model_script_args} --local_run"
        local docker_command="docker run --rm --gpus all --network=host \
            -v $(pwd)/$run_dir/scripts:/scripts \
            -v $(pwd)/$run_dir/output:/output \
            -v $(pwd)/$run_dir/logs:/logs \
            $container_image bash -c '/scripts/$(basename $model_script) $model_script_args'"

        echo "[INFO:] Executing model script..."
        eval $docker_command

        # Copy contents to result dir
        mv $run_dir $result_dir/

        echo -e "\nResults are available in $result_dir \n"
    fi

    # Handle upload if requested and execution was successful
    if [[ "$upload" == 1 ]]; then

        # Upload results to artifactory
        echo "[INFO:] Uploading consolidated results..."
        upload_to_artifactory "$result_dir" "$REMOTE_USER" "$timestamp"
    fi
}

#######################################
# Run execution on cluster
# Arguments:
#   $1 - is_hlo: Whether this is an HLO execution
#   $2 - cluster_platform: The cluster platform to use
#   $3 - config: Configuration string
#   $4 - container_image: Container image name
#   $5 - model_script: Model script path
#   $6 - model_script_args: Arguments for model script
#   $7 - hlo_files_str: String representation of HLO files array
#   $8 - xla_flags_files_str: String representation of XLA flags files array
#   $9 - configs_str: String representation of configs array
#   ${10} - run_dirs_str: String representation of run directories array
#   ${11} - upload: Whether to upload results
#   ${12} - timestamp: Current timestamp
# Returns:
#   0 if successful, 1 otherwise
#######################################
run_cluster_execution() {
    local is_hlo="$1"
    local cluster_platform="$2"
    local container_image="$3"
    local model_script="$4"
    local model_script_args="$5"
    local hlo_files_str="$6"
    local xla_flags_files_str="$7"
    local configs_str="$8"
    local run_dirs_str="$9"
    local upload="${10}"
    local timestamp="${11}"

    # Convert string representations back to arrays
    eval "local hlo_files=(${hlo_files_str})"
    eval "local xla_flags_files=(${xla_flags_files_str})"
    eval "local configs=(${configs_str})"
    eval "local run_dirs=(${run_dirs_str})"

    local result_dir="consolidated_output_${timestamp}"
    local results_file="execution_results_${timestamp}.txt"
    declare -A passed_jobs_map  # Map to store job_id -> run_dir mapping for passed jobs
    declare -A failed_jobs_map  # Map to store job_id -> run_dir mapping for failed jobs

    # Setup cluster configuration
    read -r REMOTE_HOST CLUSTER_BASE_DIR ACCOUNT REMOTE_USER <<< $(setup_cluster_config "$cluster_platform") || return 1

    # Setup SSH connection
    MASTER_SOCKET=$(setup_ssh_connection "$REMOTE_USER" "$REMOTE_HOST" "$timestamp") || return 1
    SSHX="ssh -S $MASTER_SOCKET $REMOTE_USER@$REMOTE_HOST"

    # Set up trap to ensure SSH cleanup on script exit
    trap "cleanup_ssh '$MASTER_SOCKET' '$REMOTE_USER' '$REMOTE_HOST'" EXIT

    # Check for credentials for container access in cluster
    if [[ "$CLUSTER_PLATFORM" == "b200" ]]; then
        REMOTE_USER_TEMP=${REMOTE_USER%-mfa}
        ENROOT_CREDS_FILE="/home/$REMOTE_USER_TEMP/.config/enroot/.credentials"
    else
        ENROOT_CREDS_FILE="/home/$REMOTE_USER/.config/enroot/.credentials"
    fi
    
    if ! $SSHX "test -f $ENROOT_CREDS_FILE"; then
        echo "[ERROR:] Enroot credentials file not found at $ENROOT_CREDS_FILE"
        echo "[INFO:] Cluster configuration to access gitlab containers is missing for user."
        echo "[INFO:] Please add the gitlab token to $ENROOT_CREDS_FILE at the cluster login node. (Refer to README.md file for how to setup cluster config) and try running again"
        return 1
    fi

    # Create remote directory
    if [[ "$cluster_platform" != "a100" ]]; then 
        REMOTE_PATH="$CLUSTER_BASE_DIR/$REMOTE_USER"
        $SSHX "mkdir -p $REMOTE_PATH" || return 1
    else
        REMOTE_PATH="$CLUSTER_BASE_DIR" # for a100 cluster login node, user home dir is used.
    fi

    local all_job_ids=""
    declare -A job_map  # Map to store job_id -> run_dir mapping

    # Process HLO execution
    if [[ "$is_hlo" == "1" ]]; then
        echo "[INFO:] Submitting jobs for all HLO files..."
        echo -e "[INFO:] Execution Mode: Cluster ($cluster_platform)\n" | tee -a "$results_file"
        echo -e "[INFO:] Execution Results Summary\n======================" | tee "$results_file"

        # Submit all jobs
        for ((i=0; i<${#hlo_files[@]}; i++)); do
            local hlo_file="${hlo_files[$i]}"
            local xla_flags_file="${xla_flags_files[$i]}"
            local config="${configs[$i]}"
            local run_dir="${run_dirs[$i]}"

            # Create SLURM script
            create_slurm_script "$run_dir" "$is_hlo" "$config" "$container_image" "$REMOTE_PATH" "$ACCOUNT" "$model_script" "$model_script_args" "$hlo_file" "$xla_flags_file" $cluster_platform || return 1

            echo "[INFO:] Transfering data to cluster login node."
            handle_data_transfer "to_remote" "$MASTER_SOCKET" "$REMOTE_USER" "$REMOTE_HOST" "$REMOTE_PATH" "$run_dir" || return 1

            # Submit job
            local JOB_ID=$($SSHX "sbatch $REMOTE_PATH/$run_dir/sbatch.sh") || return 1
            echo "[INFO:] Submitted job ${JOB_ID} for $hlo_file "

            all_job_ids="${all_job_ids}${JOB_ID},"
            job_map[$JOB_ID]=$run_dir
        done

        # Remove trailing comma
        all_job_ids=${all_job_ids%,}
        echo "[INFO:] All jobs submitted. Job IDs: $all_job_ids"

        # Monitor all jobs
        echo "[INFO:] Monitoring all submitted jobs..."
        IFS=',' read -ra JOB_ID_ARRAY <<< "$all_job_ids"
        for ((i=0; i<${#JOB_ID_ARRAY[@]}; i++)); do
            local job_id="${JOB_ID_ARRAY[$i]}"
            local run_dir="${job_map[$job_id]}"
            local JOB_RESULT=$(monitor_slurm_job "$job_id" "$SSHX")
            local state=$(echo "$JOB_RESULT" | cut -d':' -f1)
            local exitcode=$(echo "$JOB_RESULT" | cut -d':' -f2)

            if [[ "$state" == "COMPLETED" && "$exitcode" == "0" ]]; then
                passed_jobs_map[$job_id]="$run_dir"
                echo "[INFO:] Job $job_id completed successfully"
            else
                failed_jobs_map[$job_id]="$run_dir"
                echo "[ERROR:] Job $job_id failed with state: $state, exit code: $exitcode"
            fi
        done

        # Transfer results back
        echo "[INFO:] Transferring results back to local machine."
        for job_id in "${JOB_ID_ARRAY[@]}"; do
            local run_dir="${job_map[$job_id]}"
            echo "[INFO:] Retrieving results for job $job_id from $run_dir"

            handle_data_transfer "from_remote" "$MASTER_SOCKET" "$REMOTE_USER" "$REMOTE_HOST" "$REMOTE_PATH" "$run_dir" || return 1

            # Cleanup remote directory
            $SSHX "rm -rf $REMOTE_PATH/$run_dir"
        done

        # Print execution summary
        echo -e "\nExecution Summary:" | tee -a "$results_file"
        echo "Total Jobs: ${#JOB_ID_ARRAY[@]}" | tee -a "$results_file"
        echo "Passed: ${#passed_jobs_map[@]}" | tee -a "$results_file"
        echo "Failed: ${#failed_jobs_map[@]}" | tee -a "$results_file"

        # Print detailed job results
        echo -e "\nJob Mapping Details:" | tee -a "$results_file"
        echo "===================" | tee -a "$results_file"
        for job_id in "${JOB_ID_ARRAY[@]}"; do
            local status="FAILED"
            local run_dir="${failed_jobs_map[$job_id]:-${passed_jobs_map[$job_id]}}"
            [[ -n "${passed_jobs_map[$job_id]}" ]] && status="PASSED"
            
            # Find the index for this run_dir
            for ((i=0; i<${#run_dirs[@]}; i++)); do
                if [[ "${run_dirs[$i]}" == "$run_dir" ]]; then
                    local hlo_file="${hlo_files[$i]}"
                    echo -e "\nJob ID: $job_id" | tee -a "$results_file"
                    echo "Status: $status" | tee -a "$results_file"
                    echo "Run Directory: $run_dir" | tee -a "$results_file"
                    echo "HLO File: ${hlo_files[$i]}" | tee -a "$results_file"
                    echo "Config: ${configs[$i]}" | tee -a "$results_file"
                    echo "Tag: ${TAG_TO_FILE_MAP[$hlo_file]}" | tee -a "$results_file"
                    break
                fi
            done
        done

        # Print performance results for passed jobs
        echo -e "\nPerformance Results (Passed Jobs):" | tee -a "$results_file"
        echo "===============================" | tee -a "$results_file"
        for job_id in "${!passed_jobs_map[@]}"; do
            local run_dir="${passed_jobs_map[$job_id]}"
            # Find the index for this run_dir
            for ((i=0; i<${#run_dirs[@]}; i++)); do
                if [[ "${run_dirs[$i]}" == "$run_dir" ]]; then
                    local hlo_file="${hlo_files[$i]}"
                    local perf_file="$run_dir/output/perf_numbers.txt"
                    local perf_number="N/A"
                    [[ -f "$perf_file" ]] && perf_number=$(cat "$perf_file")

                    echo -e "\nJob ID: $job_id" | tee -a "$results_file"
                    echo "Run Directory: $run_dir" | tee -a "$results_file"
                    echo "HLO File: $hlo_file" | tee -a "$results_file"
                    echo "Config: ${configs[$i]}" | tee -a "$results_file"
                    echo "Tag: ${TAG_TO_FILE_MAP[$hlo_file]}" | tee -a "$results_file"
                    echo -e "Performance: \n$perf_number \n" | tee -a "$results_file"
                    break
                fi
            done
        done

        # Copy output from each run directory in the result dir.
        mkdir -p "$result_dir"
        for run_dir in "${run_dirs[@]}"; do
            local dest_dir="$result_dir/$run_dir"
            mkdir -p "$dest_dir"

            # Copy results file
            cp "$results_file" "$result_dir/"

            # Copy performance numbers if they exist
            if [[ -f "$run_dir/output/perf_numbers.txt" ]]; then
                cp "$run_dir/output/perf_numbers.txt" "$dest_dir/"
            fi
            
            # Copy report zip if it exists
            local report_zip=$(find "$run_dir/output" -name "*_0.zip" -type f)
            if [[ -n "$report_zip" ]]; then
                cp "$report_zip" "$dest_dir/"
            fi
        done
        
        echo -e "\nResults are available in $result_dir \n"
    else
        # Handle model execution
        local run_dir="${run_dirs[0]}"
        local config="${configs[0]}"

        # Create SLURM script
        create_slurm_script "$run_dir" "$is_hlo" "$config" "$container_image" "$REMOTE_PATH" "$ACCOUNT" "$model_script" "$model_script_args" "" "" "$$cluster_platform" || return 1

        # Transfer data to remote
        handle_data_transfer "to_remote" "$MASTER_SOCKET" "$REMOTE_USER" "$REMOTE_HOST" "$REMOTE_PATH" "$run_dir" || return 1

        # Submit and monitor job
        local JOB_ID=$($SSHX "sbatch $REMOTE_PATH/$run_dir/sbatch.sh") || return 1
        echo "[INFO:] SLURM_JOB_ID=${JOB_ID}"

        local JOB_RESULT=$(monitor_slurm_job "$JOB_ID" "$SSHX")
        echo "[INFO:] Job completed with status: $JOB_RESULT"

        # Transfer results back
        echo "[INFO:] Transferring results back to local machine."
        handle_data_transfer "from_remote" "$MASTER_SOCKET" "$REMOTE_USER" "$REMOTE_HOST" "$REMOTE_PATH" "$run_dir" || return 1

        # Copy contents to result dir
        mv $run_dir $result_dir/

        echo -e "\nResults are available in $result_dir \n"

        # Cleanup remote directory
        $SSHX "rm -rf $REMOTE_PATH/$run_dir"
    fi

    # Handle upload if requested
    if [[ "$upload" == 1 ]]; then
        echo "[INFO:] Preparing results for upload."

        # Upload results to artifactory
        echo "[INFO:] Uploading consolidated results..."
        upload_to_artifactory "$result_dir" "$REMOTE_USER" "$timestamp"
    fi

    # Cleanup SSH connection
    ssh -S "$MASTER_SOCKET" -O exit "$REMOTE_USER@$REMOTE_HOST"
}

#######################################
# Display the mapping of tags to HLO files
# Arguments:
#   None
# Returns:
#   None
#######################################
display_tag_to_files_mapping() {
    local tag_count=0
    local total_file_count=0
    
    echo ""
    echo "========================================================================"
    echo "                  SUMMARY OF TAGS TO HLO FILES MAPPING                  "
    echo "========================================================================"
    
    # Loop through all tags in the FILES_TO_TAG_MAP
    for tag in "${!FILES_TO_TAG_MAP[@]}"; do
        tag_count=$((tag_count + 1))
        local file_count=0
        
        echo "TAG [$tag_count]: $tag"
        echo "-----------------------------------------"
        
        # Split the files list by the delimiter
        IFS='|' read -ra FILES_ARRAY <<< "${FILES_TO_TAG_MAP[$tag]}"
        
        # Display each file for this tag
        for file_entry in "${FILES_ARRAY[@]}"; do
            file_count=$((file_count + 1))
            total_file_count=$((total_file_count + 1))
            
            # Split file entry into file path and config
            IFS=':' read -r file_path file_config <<< "$file_entry"
            
            echo "    Path: $file_path"
            echo ""
        done
        
        echo "  Total files for tag '$tag': $file_count"
        echo ""
    done
    
    echo "========================================================================"
    echo "SUMMARY: Found $tag_count tag(s) with a total of $total_file_count HLO file(s)"
    echo "========================================================================"
    echo ""
}

#######################################
# Main execution function
# Arguments:
#   None
# Returns:
#   0 if successful, 1 otherwise
#######################################
main() {
    local timestamp=$(date +%s)

    # Check if yq is installed
    check_yq_installation || return 1

    local tags_str="${TAGS[*]@Q}"    # Quote each element

    # Validate arguments
    validate_args "$CLUSTER_PLATFORM" "$CONFIG" "$CONTAINER_IMAGE" "$HLO_FILE" "$MODEL_SCRIPT" "$tags_str" "$IS_HLO" "$IS_MODEL" "$LIST_FILES" || exit 1

    # Process HLO files, tags if provided for HLO execution
    if [[ $IS_HLO ]]; then
        if [[ ${#TAGS[@]} -gt 0 ]]; then
            local parent_dir="$(dirname "$SCRIPT_DIR")"
            local hlo_dir="$parent_dir/hlo"
            echo -e "[INFO:] Using $hlo_dir to find HLO files associated with tag: ${TAGS[*]} \n"

            # Process each tag and accumulate files
            for tag in "${TAGS[@]}"; do
                echo "[INFO:] Processing tag: $tag"

                # Capture the output of find_hlo_by_tag into arrays
                local reading_section=""
                local temp_hlo_files=()
                local temp_xla_files=()
                local temp_configs=()
            
                while IFS= read -r line; do
                    case "$line" in
                        "BEGIN_HLO_FILES")
                            reading_section="hlo"
                            continue
                            ;;
                        "BEGIN_XLA_FLAGS_FILES")
                            reading_section="xla"
                            continue
                            ;;
                        "BEGIN_CONFIGS")
                            reading_section="config"
                            continue
                            ;;
                        *)
                            case "$reading_section" in
                                "hlo")
                                    if [[ -n "$line" ]]; then
                                        temp_hlo_files+=("$line")
                                        # Store the mapping of tag to HLO file
                                        TAG_TO_FILE_MAP["${line}"]="$tag"
                                        if [ -n "${FILES_TO_TAG_MAP[$tag]}" ]; then
                                            FILES_TO_TAG_MAP["$tag"]="${FILES_TO_TAG_MAP[$tag]}|${line}"
                                        else
                                            FILES_TO_TAG_MAP[$tag]="${line}"
                                        fi
                                    fi
                                    ;;
                                "xla")
                                    [[ -n "$line" ]] && XLA_FLAGS_FILES+=("$line")
                                    ;;
                                "config")
                                    [[ -n "$line" ]] && CONFIGS+=("$line")
                                    ;;
                            esac
                            ;;
                    esac
                done < <(find_hlo_by_tag "$tag" "$hlo_dir" "$CLUSTER_PLATFORM" "$CONFIG" "$LIST_FILES")
            
                HLO_FILES+=("${temp_hlo_files[@]}")
            done

            if [[ ${#HLO_FILES[@]} -eq 0 ]]; then
                echo "[ERROR:] Failed to find HLO files with tag ${TAGS[*]}"
                exit 1
            fi

            #if --list_files arg is provided by user, list all the files by tags and exit.
            if [[ -n $LIST_FILES ]]; then
                display_tag_to_files_mapping
                return 0
            fi

            # Print found files and configurations
            echo -e "[INFO:] Found following HLO files, xla_flags_files and configs associated with tag: ${TAGS[*]} \n"
            for ((i=0; i<${#HLO_FILES[@]}; i++)); do
                echo "[INFO:] HLO file: ${HLO_FILES[$i]} "
                echo "[INFO:] XLA flags file: ${XLA_FLAGS_FILES[$i]} "
                echo "[INFO:] Config: ${CONFIGS[$i]}"
                echo -e "\n"
            done
        else
            # Handle single HLO file case
            HLO_FILES=("$HLO_FILE")
            local hlo_parent_dir=$(dirname "$HLO_FILE")

            # Check for tags.yaml and get config
            if [[ -f "$hlo_parent_dir/tags.yaml" ]]; then
                if [[ -z "$CONFIG" ]]; then
                    CONFIG=$(yq eval ".config // \"\"" "$hlo_parent_dir/tags.yaml" 2>/dev/null)
                    if [[ -z "$CONFIG" ]]; then
                        echo "[ERROR:] No config found in tags.yaml"
                        return 1
                    fi
                fi
            fi

            # Look for xla_flags.txt
            if [[ -f "$hlo_parent_dir/xla_flags.txt" ]]; then
                XLA_FLAGS_FILE="$hlo_parent_dir/xla_flags.txt"
            else
                echo "[WARNING:] No xla_flags.txt found in $hlo_parent_dir"
            fi
        
            XLA_FLAGS_FILES=("$XLA_FLAGS_FILE")
            CONFIGS=("$CONFIG")
        
            for ((i=0; i<${#HLO_FILES[@]}; i++)); do
                echo "[INFO:] HLO file: ${HLO_FILES[$i]} "
                echo "[INFO:] XLA flags file: ${XLA_FLAGS_FILES[$i]} "
                echo "[INFO:] Config: ${CONFIGS[$i]}"
                echo -e "\n"
            done
        
            TAG_TO_FILE_MAP["$HLO_FILE"]="No tag"
        fi

        # Setup directories
        local hlo_files_str="${HLO_FILES[*]@Q}"
        local xla_flags_str="${XLA_FLAGS_FILES[*]@Q}"
        RUN_DIRS=$(setup_directories "$timestamp" "$IS_HLO" "$hlo_files_str" "$xla_flags_str" "$MODEL_SCRIPT") || exit 1
        IFS=' ' read -ra RUN_DIRS <<< "$RUN_DIRS"

        # Print created run directories
        echo "[INFO:] Created following run directories for each HLO file:"
        for ((i=0; i<${#HLO_FILES[@]}; i++)); do
            echo "[INFO:] HLO file: ${HLO_FILES[$i]} "
            echo "[INFO:] RUN DIR: ${RUN_DIRS[$i]}"
            echo -e "\n"
        done

        # Prepare arguments for execution
        local hlo_files_str="${HLO_FILES[*]@Q}"
        local xla_flags_str="${XLA_FLAGS_FILES[*]@Q}"
    else    
        # model execution mode.
        RUN_DIRS=$(setup_directories "$timestamp" "$IS_HLO" "" "" "$MODEL_SCRIPT") || exit 1
        CONFIGS=("$CONFIG")
    fi
    local run_dirs_str="${RUN_DIRS[*]@Q}"
    local configs_str="${CONFIGS[*]@Q}"

    # Execute based on run type
    if [[ $CLUSTER_PLATFORM ]]; then
        run_cluster_execution "$IS_HLO" "$CLUSTER_PLATFORM" "$CONTAINER_IMAGE" "$MODEL_SCRIPT" "$MODEL_SCRIPT_ARGS" "$hlo_files_str" "$xla_flags_str" "$configs_str" "$run_dirs_str" "$upload" "$timestamp"
    else
        run_local_container "$run_dirs_str" "$IS_HLO" "$CONTAINER_IMAGE" "$MODEL_SCRIPT" "$MODEL_SCRIPT_ARGS" "$hlo_files_str" "$xla_flags_str" "$upload" "$timestamp"
    fi
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --cluster_platform) CLUSTER_PLATFORM="$2"; shift 2 ;;
        --hlo) 
            IS_HLO=1
            # Check if next argument exists and doesn't start with --
            if [[ -n "$2" && ! "$2" =~ ^-- ]]; then
                HLO_FILE="$2"
                shift
            fi
            shift 
            ;;
        --model)
            IS_MODEL=1
            # Check if next argument exists and doesn't start with --
            if [[ -n "$2" && ! "$2" =~ ^-- ]]; then
                MODEL_SCRIPT="$2"
                shift
            fi
            shift
            ;;
        --config) CONFIG="$2"; shift 2 ;;
        --upload) upload=1; shift ;;
        --model_script_args) MODEL_SCRIPT_ARGS="$2"; shift 2 ;;
        --container_image) CONTAINER_IMAGE="$2"; shift 2 ;;
        --list_files) LIST_FILES=1; shift ;;

        --tags) 
            shift
            # Keep reading tags until we hit another flag or run out of arguments
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                TAGS+=("$1")
                shift
            done
            ;;
        *) echo "Error: Unknown argument '$1'"; print_usage; exit 1 ;;
    esac
done

# Execute main function
main