import os
import torch
from model import Transformer, Informer, Reformer, Flowformer, Flashformer, \
    iTransformer, iInformer, iReformer, iFlowformer, iFlashformer,\
     AdaMixFormer,SAG_Moe,SAG_Moe_Ablation, SAG_Moe_wo_TSGA, SAG_Moe_Full,SAG_Moe_wo_CFAA, SAG_Moe_wo_SAG, SAG_Moe_Static


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'Transformer': Transformer,
            'Informer': Informer,
            'Reformer': Reformer,
            'Flowformer': Flowformer,
            'Flashformer': Flashformer,
            'iTransformer': iTransformer,
            'iInformer': iInformer,
            'iReformer': iReformer,
            'iFlowformer': iFlowformer,
            'iFlashformer': iFlashformer,
            'SAG-Moe': SAG_Moe,
            'SAG-Moe-Full': SAG_Moe_Full,
            'SAG-Moe-wo-TSGA': SAG_Moe_wo_TSGA,
            'SAG-Moe-wo-CFAA': SAG_Moe_wo_CFAA,
            'SAG-Moe-wo-SAG': SAG_Moe_wo_SAG,
            'SAG-Moe-Static': SAG_Moe_Static,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        # 直接使用模型字典，每个消融实验都有独立的模型文件
        model = self.model_dict[self.args.model].Model(self.args).float()
        return model

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
