ncu=/usr/local/cuda-12.4/bin/ncu
filesprefix=/home/easyai/SIGMOD/Project/Files/gunrock/
dataprefix=/home/easyai/SIGMOD/Project/Data/gunrock/

datasets=("cit-Patents_weight.mtx" "hollywood-2009_weight.mtx" "indochina_weight.mtx" "kron_g500-logn21_weight.mtx" "soc-LiveJournal1_weight.mtx" "soc-orkut_weight.mtx" "soc-sinaweibo_weight.mtx" "soc-twitter_weight.mtx")
names=("CP" "HW" "IC" "KG" "LJ" "OR" "SW" "ST")
len=8

# datasets=("cit-Patents_weight.mtx")
# names=("CP")
# len=1

# pr
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Gunrock_PR_"$name"_All"
    file=$filesprefix$suffix
    dataset=$dataprefix$data

    sudo $ncu --metrics gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file pr -m $dataset
done

# # bfs
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="Gunrock_BFS_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data

#     sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file bfs -m $dataset -s 0
# done

# # hits
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="Gunrock_HITS_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data


#     sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on  -o $file hits -m $dataset
# done

# # sssp 
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="Gunrock_SSSP_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data
#     sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file sssp -m $dataset
# done

# # cc 
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="Gunrock_CC_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data


#     sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $file bc -m $dataset
# done