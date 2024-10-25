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

    suffix="Gunrock_PR_"$name"_Common"
    file=$filesprefix$suffix
    dataset=$dataprefix$data

    sudo $ncu -o $file pr -m $dataset
done

# bfs
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Gunrock_BFS_"$name"_Common"
    file=$filesprefix$suffix
    dataset=$dataprefix$data

    sudo $ncu -o $file bfs -m $dataset -s 0
done

# hits
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Gunrock_HITS_"$name"_Common"
    file=$filesprefix$suffix
    dataset=$dataprefix$data


    sudo $ncu -o $file hits -m $dataset
done

# sssp 
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Gunrock_SSSP_"$name"_Common"
    file=$filesprefix$suffix
    dataset=$dataprefix$data
    sudo $ncu -o $file sssp -m $dataset
done

# cc 
for ((i = 0; i < len; i ++))
do
    data=${datasets[i]}
    name=${names[i]}

    suffix="Gunrock_CC_"$name"_Common"
    file=$filesprefix$suffix
    dataset=$dataprefix$data


    sudo $ncu -o $file bc -m $dataset
done