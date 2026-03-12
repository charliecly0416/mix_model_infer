# 模型融合

这个代码提供了两个模型融合的方法, 第一个方法为当前目录下的src中的代码(性能较差), 第二个方法为model_fuse文件夹下的代码. 最终使用的是model_fuse文件夹下面的方法(性能达标).

## 参考文献
ensemble learning for heterogeneous large language models with deep parallel collaboration (第一个方法)
breaking the ceiling of the LLM community by treating token generation as a classification for ensembling(第二个方法)

## 环境
```bash
conda create --name fuse_model python=3.9
conda acitivate fuse_model
cd model_fuse/fuse_qwen_cpmbee
pip install -r requirements.txt
```

## 驱动和cann版本
~~~
# version: 1.0
runtime_running_version=[7.3.0.1.231:8.0.RC2]
compiler_running_version=[7.3.0.1.231:8.0.RC2]
hccl_running_version=[7.3.0.1.231:8.0.RC2]
opp_running_version=[7.3.0.1.231:8.0.RC2]
toolkit_running_version=[7.3.0.1.231:8.0.RC2]
aoe_running_version=[7.3.0.1.231:8.0.RC2]
ncs_running_version=[7.3.0.1.231:8.0.RC2]
opp_kernel_running_version=[7.3.0.1.231:8.0.RC2]
runtime_upgrade_version=[7.3.0.1.231:8.0.RC2]
compiler_upgrade_version=[7.3.0.1.231:8.0.RC2]
hccl_upgrade_version=[7.3.0.1.231:8.0.RC2]
opp_upgrade_version=[7.3.0.1.231:8.0.RC2]
toolkit_upgrade_version=[7.3.0.1.231:8.0.RC2]
aoe_upgrade_version=[7.3.0.1.231:8.0.RC2]
ncs_upgrade_version=[7.3.0.1.231:8.0.RC2]
opp_kernel_upgrade_version=[7.3.0.1.231:8.0.RC2]
runtime_installed_version=[7.3.0.1.231:8.0.RC2]
compiler_installed_version=[7.3.0.1.231:8.0.RC2]
hccl_installed_version=[7.3.0.1.231:8.0.RC2]
opp_installed_version=[7.3.0.1.231:8.0.RC2]
toolkit_installed_version=[7.3.0.1.231:8.0.RC2]
aoe_installed_version=[7.3.0.1.231:8.0.RC2]
ncs_installed_version=[7.3.0.1.231:8.0.RC2]
opp_kernel_installed_version=[7.3.0.1.231:8.0.RC2]
~~~

~~~
npu-smi 24.1.rc2
Version: 24.1.rc2
~~~

## 运行代码

```bash
python main.py
```

## 运行结果
![融合模型](images/result_fusion_model.png)

与cpmbee和qwen结果对比
![qwen](images/result_qwen7b.png)
![cpmbee](images/result_cpmbee2b.png)
