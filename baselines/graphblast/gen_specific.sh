ncu=ncu

# the files generated in docker will be placed in the current dircetory
# this fileprefix is the path to local file through docker cp command
filesprefix=/home/easyai/SIGMOD/Project/Files/graphblast/

dataprefix=/root/data

datasets=("cit-Patents_weight.mtx" "hollywood-2009_weight.mtx" "indochina_weight.mtx" "kron_g500-logn21_weight.mtx" "soc-LiveJournal1_weight.mtx" "soc-orkut_weight.mtx" "soc-sinaweibo_weight.mtx" "soc-twitter_weight.mtx")
names=("CP" "HW" "IC" "KG" "LJ" "OR" "SW" "ST")
len=8

# datasets=("cit-Patents_weight.mtx")
# names=("CP")
# len=1

# pr
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="GraphBlast_PR_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data

#     sudo $ncu -o $file pr --niter 1  
    
# done

# bfs
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="GraphBlast_BFS_"$name"_Specific"
    file=$filesprefix$suffix
    dataset=$dataprefix$data

    sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $suffix bfs --niter 1 --skip_cpu_verify 1 $dataset
done

# # hits
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="GraphBlast_HITS_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data


#     sudo $ncu -o $file hits -m $dataset
# done

# sssp 
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="GraphBlast_SSSP_"$name"_Specific"
    file=$filesprefix$suffix
    dataset=$dataprefix$data
    sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $suffix sssp --niter 1 --skip_cpu_verify 1 $dataset
done

# cc 
# for ((i = 0; i < len; i ++))
# do
#     data=${datasets[i]}
#     name=${names[i]}

#     suffix="GraphBlast_CC_"$name"_Specific"
#     file=$filesprefix$suffix
#     dataset=$dataprefix$data


#     sudo $ncu --metrics gpu__time_duration,dram__bytes_read,lts__t_requests_srcunit_tex_op_read,smsp__sass_thread_inst_executed_op_integer_pred_on,lts__d_atomic_input_cycles_active,smsp__sass_thread_inst_executed_op_fp32_pred_on -o $suffix cc --niter 1 --skip_cpu_verify 1 $dataset
# done