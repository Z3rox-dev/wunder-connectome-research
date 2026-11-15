"""Final CPU audit of saved weights and fixed training recipe."""
import json
import torch
from experiment import HERE, AdapterModel, verify_sources, sha


def main():
    protocol = verify_sources()
    results = {}
    for kind in ['head','shared','regime']:
        path = HERE/kind/'epoch3.pt'
        saved = torch.load(path,map_location='cpu',weights_only=False)
        meta = saved['manifest']
        assert meta['kind'] == kind and meta['protocol_sha256'] == sha(HERE/'protocol.json')
        for key in ['fit_indices','tune_indices','seed','epochs','optimizer']:
            assert meta[key] == protocol[key]
        assert saved['history'][-1]['epoch'] == 3
        assert all(torch.isfinite(p).all() for p in saved['sd'].values())
        model = AdapterModel(kind,device='cpu')
        model.load_state_dict(saved['sd'],strict=True)
        assert model.body_unchanged()
        names = [n for n,p in model.named_parameters() if p.requires_grad]
        assert names == meta['trainable_names']
        norms = []
        if kind != 'head':
            for cell in model.core.rnn.cells:
                change = cell.lin.B @ cell.lin.A
                nn = torch.linalg.vector_norm(change,dim=(1,2))
                assert (nn > 0).all()
                norms.append({'delta_frobenius_by_group':nn.tolist(),
                              'relative_to_source':(nn/cell.lin.base.weight.norm()).tolist()})
        results[kind] = {'checkpoint_sha256':sha(path),'body_and_decoder_bitwise_unchanged':True,
                         'all_tensors_finite':True,'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
                         'adapter_norms_by_layer':norms}
    results['passed'] = True
    results['V2_rows_read'] = 0
    (HERE/'final_audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results),flush=True)


if __name__=='__main__':main()
