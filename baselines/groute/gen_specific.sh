# generate Specific profiling files for selected application

ncu=/usr/local/cuda-12.4/bin/ncu
filesprefix=/home/easyai/SIGMOD/Project/Files/groute/
dataprefix=/home/easyai/SIGMOD/Project/Data/groute/

datasets=("cit-Patents_sgr" "hollywood-2009_sgr" "indochina_sgr" "kron_g500-logn21_sgr" "soc-LiveJournal1_sgr" "soc-orkut_sgr" "soc-sinaweibo_sgr" "soc-twitter_sgr")
names=("CP" "HW" "IC" "KG" "LJ" "OR" "SW" "ST")
len=8

# pr 
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Groute_PR_"$name"_Specific"
    file=$filesprefix$suffix
    dataset=$dataprefix$data

    sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file pr --graphfile $dataset --num_gpus 1 --max_pr_iterations 1 --single true
done

# bfs
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Groute_BFS_"$name"_Specific"
    file=$filesprefix$suffix
    dataset=$dataprefix$data


    sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file bfs --graphfile $dataset --num_gpus 1 --source_node 1 --single true
done

# sssp 
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Groute_SSSP_"$name"_Specific"
    file=$filesprefix$suffix
    dataset=$dataprefix$data
    sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file sssp --graphfile $dataset --num_gpus 1 --source_node 1 --single true
done

# cc 
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Groute_CC_"$name"_Specific"
    file=$filesprefix$suffix
    dataset=$dataprefix$data


    sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file cc --graphfile $dataset --num_gpus 1
done