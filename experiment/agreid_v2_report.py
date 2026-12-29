"""Ranking and identity-cohesion reports from frozen AG-ReID.v2 feature caches."""
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image,ImageOps
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from agreid_v2_data import CAMERAS,PROTOCOLS,cohesion,evaluate,paired_intervals,selected_indices
from checkpoint_utils import save_json

COLORS = ('#245cba','#c36b12')
PRIMARY = ('aerial_to_ground','ground_to_aerial')


def csv_file(path,rows,fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def figure_file(fig,path):
    fig.savefig(path,dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def feature_health(features,raw_norms,selection):
    sample = np.asarray(features[selection],dtype=np.float64)
    centered = sample-sample.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(centered.T@centered/max(1,len(sample)-1))
    eigenvalues = np.maximum(eigenvalues,0)[::-1]
    total = float(eigenvalues.sum())
    proportions = eigenvalues/total if total>1e-15 else np.zeros_like(eigenvalues)
    positive = proportions[proportions>1e-15]
    effective_rank = float(np.exp(-np.sum(positive*np.log(positive)))) if len(positive) else 0.
    norms = np.asarray(raw_norms,dtype=np.float64)
    distances = np.clip(1-sample@sample.T,0,2)
    upper = distances[np.triu_indices(len(sample),1)]
    return {'effective_centered_rank':effective_rank,'sample_total_variance':total,
            'sample_images':len(sample),'median_random_pair_distance':float(np.median(upper)),
            'raw_feature_norm_mean':float(norms.mean()),'raw_feature_norm_std':float(norms.std()),
            'minimum_raw_norm':float(norms.min()),'nonfinite_feature_values':int((~np.isfinite(sample)).sum())},proportions,upper


def paired_plot(output,models,names,rank_results,queries,stats,health,spectra):
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    x = np.arange(2)
    for j,model in enumerate(models):
        for ax,metric,title in zip(axes,['mAP','rank1'],['Retrieval mAP','Retrieval Rank-1']):
            heights = [100*rank_results[model][p][metric] for p in PRIMARY]
            bars = ax.bar(x+(j-.5)*.32,heights,.30,color=COLORS[j],label=names[model])
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
            ax.set_title(title);ax.set_xticks(x,['Aerial -> Ground','Ground -> Aerial']);ax.set_ylabel('%')
            ax.set_ylim(0,max(5,max(100*rank_results[m][p][metric] for m in models for p in PRIMARY)*1.25))
            ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8);fig.tight_layout();figure_file(fig,output/'ranking.png')
    fig,axes = plt.subplots(1,2,figsize=(12,4))
    for ax,protocol in zip(axes,PRIMARY):
        values = [r[key] for model in models for r in queries[model] if r['protocol']==protocol
                  for key in ('nearest_true_distance','nearest_wrong_distance') if r[key] is not None]
        bins = np.linspace(min(values),max(values)+1e-8,60)
        for j,model in enumerate(models):
            selected = [r for r in queries[model] if r['protocol']==protocol]
            for key,style,label in [('nearest_true_distance','-','nearest correct'),('nearest_wrong_distance','--','nearest wrong')]:
                candidates = [r[key] for r in selected if r[key] is not None]
                if not candidates:continue
                ax.hist(candidates,bins=bins,density=True,histtype='step',ls=style,
                        color=COLORS[j],lw=1.7,label=names[model]+' / '+label)
        ax.set(title=protocol.replace('_',' ').title(),xlabel='Cosine distance (lower = closer)',ylabel='Density')
        ax.legend(fontsize=7,frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Hardest-candidate distances; no acceptance threshold')
    fig.tight_layout();figure_file(fig,output/'distance_separation.png')
    first = {r['identity']:r for r in stats[models[0]]};second = {r['identity']:r for r in stats[models[1]]}
    ids = sorted(set(first)&set(second))
    fig,axes = plt.subplots(1,2,figsize=(11,4.7))
    for ax,key,title in [(axes[0],'within_median','Same-person compactness (lower = tighter)'),
                         (axes[1],'median_relative_centroid_margin','Scale-adjusted centroid separation (higher = better)')]:
        a,b = np.array([first[i][key] for i in ids]),np.array([second[i][key] for i in ids])
        ax.scatter(a,b,s=12,alpha=.5,c='#245cba')
        lo,hi = min(a.min(),b.min()),max(a.max(),b.max())
        ax.plot([lo,hi],[lo,hi],ls='--',c='#555',lw=1)
        ax.set(title=title,xlabel=names[models[0]],ylabel=names[models[1]])
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Each point is the same labeled identity in both models')
    fig.tight_layout();figure_file(fig,output/'identity_cohesion_and_separation.png')
    fig,ax = plt.subplots(figsize=(8,3.8))
    for j,model in enumerate(models):
        values = spectra[model]
        ax.plot(np.arange(1,len(values)+1),np.cumsum(values),color=COLORS[j],
                label=names[model]+f' (effective rank {health[model]["effective_centered_rank"]:.1f})')
    ax.set(xlabel='Feature components',ylabel='Cumulative centered variance',title='Feature diversity diagnostic; not an accuracy metric',xlim=(1,200),ylim=(0,1.02))
    ax.legend(fontsize=8);ax.grid(alpha=.2);figure_file(fig,output/'feature_diversity.png')


def make_clusters(output,records,features,models,names,groups,args):
    entries = []
    for group,identities in groups.items():
        chosen = selected_indices(records,identities,args['plot_images_per_identity'])
        ids = np.asarray([records[i]['identity'] for i in chosen])
        cameras = np.asarray([records[i]['camera'] for i in chosen])
        colors = dict(zip(identities,plt.colormaps['tab10'](np.arange(len(identities))%10)))
        projected = {}
        for model in models:
            values = np.asarray(features[model][chosen])
            if np.linalg.norm(values-values.mean(axis=0))<1e-10:
                projected[model] = np.zeros((len(chosen),2))
            else:
                reduced = PCA(n_components=min(50,len(chosen)-1,768),random_state=42).fit_transform(values)
                projected[model] = reduced[:,:2] if args['no_tsne'] else TSNE(n_components=2,
                    perplexity=min(30,(len(chosen)-1)/3),init='pca',learning_rate='auto',max_iter=1000,random_state=42).fit_transform(reduced)
        fig,axes = plt.subplots(1,2,figsize=(13,5.8))
        for ax,model in zip(axes,models):
            for identity in identities:
                for camera,marker in [(0,'o'),(2,'^'),(3,'s')]:
                    mask = (ids==identity)&(cameras==camera)
                    ax.scatter(*projected[model][mask].T,s=24,color=colors[identity],marker=marker,alpha=.75,
                               edgecolors='white',linewidths=.25)
            ax.set_title(names[model],fontsize=12);ax.set_xticks([]);ax.set_yticks([])
            ax.spines[['top','right','bottom','left']].set_visible(False)
        handles = [Line2D([],[],marker='o',ls='',color=colors[i],label=i) for i in identities]
        fig.legend(handles=handles,ncol=min(5,len(identities)),loc='lower center',bbox_to_anchor=(.5,.045),fontsize=8,frameon=False)
        fig.suptitle(group.replace('_',' ')+' | '+('PCA' if args['no_tsne'] else 't-SNE'),fontsize=13)
        fig.text(.5,.015,'Circle = aerial; triangle = wearable; square = CCTV. Same images/colors; independent projection axes.',ha='center',fontsize=8,color='#586574')
        fig.subplots_adjust(top=.87,bottom=.18,wspace=.08)
        filename = group+'.png';figure_file(fig,output/filename)
        csv_file(output/(group+'_coordinates.csv'),[
            {'model':model,'dataset_index':int(index),'identity':records[index]['identity'],
             'camera':records[index]['camera'],'path':records[index]['path'],
             'x':float(projected[model][row,0]),'y':float(projected[model][row,1])}
            for model in models for row,index in enumerate(chosen)])
        entries.append({'group':group,'identities':identities,'sampled_images':len(chosen),'figure':'plots/'+filename})
    return entries


def make_montages(directory,records,identities,stats,models,names):
    directory.mkdir(exist_ok=True)
    indexed = {m:{r['identity']:r for r in stats[m]} for m in models}
    for identity in identities:
        selected = selected_indices(records,[identity],9)
        fig,axes = plt.subplots(1,9,figsize=(12,3),squeeze=False)
        for ax in axes[0]:ax.axis('off')
        for ax,index in zip(axes[0],selected):
            record = records[index]
            with Image.open(record['path']) as original:
                picture = ImageOps.pad(original.convert('RGB'),(125,220),color=(245,246,249))
            ax.imshow(picture)
            ax.set_title(CAMERAS[record['camera']]+f'\nF{record["frame"]}',fontsize=8)
        text = ' | '.join(names[m]+f': median {indexed[m][identity]["within_median"]:.4f}, relative margin {indexed[m][identity]["median_relative_centroid_margin"]:.3f}' for m in models)
        fig.suptitle(identity+' | '+str(indexed[models[0]][identity]['images'])+' test images\n'+text,fontsize=10)
        fig.subplots_adjust(left=.01,right=.99,bottom=.03,top=.73,wspace=.05)
        figure_file(fig,directory/(identity+'.jpg'))


def write_summary(output,manifest,result,extremes):
    models = manifest['arguments']['models'];names = {m:manifest['models'][m]['name'] for m in models}
    data = manifest['dataset'];first,second = models
    lines = ['# AG-ReID.v2 checkpoint comparison','',names[first]+' vs '+names[second],'']
    if data['validation_subset']:lines += ['VALIDATION SUBSET ONLY: these are not full benchmark results.','']
    lines += [f'Data: {data["selected_identities"]} test identities, {data["selected_query_images"]} query images, {data["selected_gallery_images"]} gallery images. train_all images are not used.',
        'Both frozen Swin-Small checkpoints use identical 384x128 RGB preprocessing, normalized pre-BN FP32 features and semantic weight 0.2. No fine-tuning, re-ranking or accept/reject threshold. Labels use the complete P...T...A... string.',
        'These Market-trained checkpoints are evaluated cross-dataset; this is not a comparison with published AG-trained baselines.','',
        '## Recognition accuracy','',
        '| Direction | Model | mAP | Rank-1 | Rank-5 | Evaluated queries | Gallery |',
        '|---|---|---:|---:|---:|---:|---:|']
    difference_lines = []
    for protocol in PRIMARY:
        for model in models:
            r = result['retrieval'][model][protocol]
            lines.append(f'| {protocol} | {names[model]} | {100*r["mAP"]:.2f}% | {100*r["rank1"]:.2f}% | {100*r["rank5"]:.2f}% | {r["queries"]} | {r["gallery"]} |')
        for key,label in [('AP','identity-macro mAP'),('rank1','identity-macro Rank-1')]:
            r = result['paired_identity_intervals'][protocol][key]
            difference_lines.append(f'- {protocol}: first minus second {label} = {r["first_minus_second_pp"]:+.2f} points; identity-bootstrap 95% interval [{r["CI95_low_pp"]:+.2f}, {r["CI95_high_pp"]:+.2f}].')
    lines += ['']+difference_lines+['','Camera-specific breakdowns are in ranking_summary.csv. Queries without positive gallery images are explicitly counted, not silently treated as correct.','',
        '## Cohesion, separation and extreme individuals','',
        f'- First model has a lower same-person median distance for {result["cohesion_comparison"]["first_lower_within_median"]}/{result["cohesion_comparison"]["compared_identities"]} individuals.',
        f'- First model has a larger scale-adjusted centroid margin for {result["cohesion_comparison"]["first_higher_relative_margin"]}/{result["cohesion_comparison"]["compared_identities"]} individuals.',
        '- Image-distance relationship correlation between models: '+
        (f'{result["image_relationship_spearman"]:.4f}' if result['image_relationship_spearman'] is not None else 'undefined because a sampled distance distribution is constant')+'. Agreement is not accuracy.',
        'Compactness is the exact median cosine distance over every distinct same-person image pair, computed in the original 768-dimensional normalized space. Lower is tighter. All query/gallery test images are included. No 2D projection distances are used for rankings.',
        'Camera-balanced cross-view means are also saved so repeated images from one view cannot hide cross-view inconsistency. Centroid separation compares each image to its leave-one-out own-person center and the closest other-person center; this is a labeled feature diagnostic, not the official retrieval metric.',
        'Lower raw distances alone do not establish a better model. Check normalized separation and actual retrieval together.','']
    for model in models:
        lines += ['### '+names[model],'',
            '| Group | Identity | Images | Median within-person distance | Cross-view mean | Relative centroid margin |',
            '|---|---|---:|---:|---:|---:|']
        for category in ('most_cohesive','most_disparate'):
            for r in extremes[model][category]:
                cross = f'{r["camera_balanced_cross_view_mean"]:.4f}' if r['camera_balanced_cross_view_mean'] is not None else 'N/A'
                lines.append(f'| {category} | {r["identity"]} | {r["images"]} | {r["within_median"]:.4f} | {cross} | {r["median_relative_centroid_margin"]:.3f} |')
    lines += ['','## Feature diversity / collapse checks','',
        '| Model | Effective centered rank | Sample total variance | Mean raw feature norm |',
        '|---|---:|---:|---:|']
    for model in models:
        r = result['feature_health'][model]
        lines.append(f'| {names[model]} | {r["effective_centered_rank"]:.2f} | {r["sample_total_variance"]:.5f} | {r["raw_feature_norm_mean"]:.2f} |')
    lines += ['','These diagnostics can reveal nonfinite, constant or unusually concentrated features. A single low variance/rank value is not proof of model damage; compare recognition, negative-person separation and the other checkpoint.','',
        '## What to inspect manually','',
        '- Open the paired cluster plots and original-image montages for the most cohesive/disparate people from each model. Both panels use exactly the same selected people/images.',
        '- Look for camera/view changes, pose, occlusion, crop quality and repeated near-identical frames. Dataset labels are ground truth; model predictions do not relabel the people.',
        '- Check whether difficult individuals remain difficult for both models, or only one. Compare per_identity_comparison.csv and per-query failures.',
        '- Primary accuracy requires no manual identity labeling. Human inspection explains the patterns; avoid claiming unannotated pose/occlusion causes as established facts.',
        '','## Interpretation','',
        'For Local-Market vs Official-Market, compare both retrieval directions and original-space cohesion/separation to judge reproduction behavior.',
        'The test set is finite and correlated within recordings. Paired bootstrap intervals resample identities, not independent retraining runs. Most cohesive/disparate examples are selected extremes, not representative accuracy samples.',
        '','References: [official AG-ReID.v2 repository](https://github.com/huynguyen792/AG-ReID.v2), [official evaluation split counts](https://agreid23.github.io/), [official full-identity parser](https://github.com/agreid23/AG-ReID/blob/master/fastreid/data/datasets/agreid.py).','']
    (output/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')


def write_html(output,manifest,result,extremes,cluster_entries):
    models = manifest['arguments']['models'];names = {m:manifest['models'][m]['name'] for m in models}
    title = names[models[0]]+' vs '+names[models[1]]
    escape = html.escape
    page = ['<!doctype html><meta charset="utf-8"><title>'+escape(title)+'</title>',
        '<style>body{font:15px/1.55 system-ui;background:#f2f5f9;margin:25px auto;max-width:1250px;padding:15px;color:#20304a}h1,h2{color:#17304f}table{border-collapse:collapse;background:white;width:100%;margin:16px 0}td,th{padding:9px;border:1px solid #dce3eb;text-align:left}th{background:#17304f;color:white}img{max-width:100%;background:white}article{padding:16px;background:white;margin:20px 0;border-radius:8px}.note{background:#e6eefb;padding:14px}a{color:#245cba}</style>',
        '<h1>'+escape(title)+'</h1><p>AG-ReID.v2 frozen-checkpoint analysis | '+str(manifest['dataset']['selected_identities'])+' test identities</p>',
        '<p class="note">Identical inputs and original-space features; no training, re-ranking or acceptance threshold. '
        +('VALIDATION SUBSET: not full benchmark results.' if manifest['dataset']['validation_subset'] else 'Both aerial→ground and ground→aerial directions are evaluated.')+'</p>',
        '<p><a href="SUMMARY.md">Detailed summary</a> | <a href="metrics.json">Metrics</a> | <a href="per_identity_comparison.csv">All identity comparisons</a> | <a href="per_query.csv">Every query / failure</a></p>',
        '<h2>1. Recognition accuracy</h2><table><tr><th>Direction</th><th>Model</th><th>mAP</th><th>Rank-1</th><th>Queries / Gallery</th></tr>']
    for protocol in PRIMARY:
        for model in models:
            r = result['retrieval'][model][protocol]
            page.append(f'<tr><td>{protocol}</td><td>{escape(names[model])}</td><td>{100*r["mAP"]:.2f}%</td><td>{100*r["rank1"]:.2f}%</td><td>{r["queries"]} / {r["gallery"]}</td></tr>')
    page += ['</table><img src="plots/ranking.png"><p><a href="ranking_summary.csv">View all camera-specific results</a></p>',
        '<h2>2. Cohesion and identity separation</h2><p>Shorter within-person distances mean more cohesive features. Check separation from wrong identities too; a tight feature space can still confuse people.</p>',
        '<img src="plots/identity_cohesion_and_separation.png"><img src="plots/distance_separation.png">']
    visualized = {i for entry in cluster_entries for i in entry['identities']}
    for model in models:
        page.append('<h2>'+escape(names[model])+': most cohesive and most disparate people</h2>')
        page.append('<table><tr><th>Group</th><th>Identity / images</th><th>Within-person median</th><th>Relative separation</th><th>Nearest confusing identity</th></tr>')
        for group in ('most_cohesive','most_disparate'):
            for r in extremes[model][group]:
                identity = r['identity']
                link = '<a href="individuals/'+identity+'.jpg">'+identity+'</a>' if identity in visualized else identity
                page.append(f'<tr><td>{group}</td><td>{link} / {r["images"]}</td><td>{r["within_median"]:.4f}</td><td>{r["median_relative_centroid_margin"]:.3f}</td><td>{r["most_confusable_identity"]}</td></tr>')
        page.append('</table>')
    page += ['<h2>3. Paired cluster plots and original-image examples</h2><p>Each selection is shown in both models using identical camera-balanced, temporally spread samples. Projection axes are independent. Click a person image sheet to inspect it at full size.</p>']
    for entry in cluster_entries:
        page.append('<article><h3>'+escape(entry['group'].replace('_',' '))+'</h3><img src="'+entry['figure']+'">')
        for identity in entry['identities']:
            page.append('<details><summary>'+identity+' original images</summary><a href="individuals/'+identity+'.jpg"><img loading="lazy" src="individuals/'+identity+'.jpg"></a></details>')
        page.append('</article>')
    page += ['<h2>4. Feature diversity and validity</h2><img src="plots/feature_diversity.png">',
        '<p>Inspect effective feature rank, raw norms and variance alongside retrieval and separation. None alone establishes model damage.</p>',
        '<p>Ground-truth identities are the full folder/filename IDs. train_all pixels are excluded. Pose/occlusion explanations require image inspection; no sensitive identity attributes are inferred.</p>']
    (output/'index.html').write_text('\n'.join(page),encoding='utf-8')


@threadpool_limits.wrap(limits=4)
def make_report(output):
    output = Path(output)
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    records = json.loads((output/'dataset_manifest.json').read_text(encoding='utf-8'))
    args = manifest['arguments'];models = args['models'];names = {m:manifest['models'][m]['name'] for m in models}
    plot_dir = output/'plots';plot_dir.mkdir(exist_ok=True)
    features = {};norms = {};rank_results = {};query_rows = {};id_rows = {};stats = {};health = {};spectra = {};pair_distances = {}
    rng = np.random.default_rng(42);sample = np.sort(rng.choice(len(records),min(800,len(records)),replace=False))
    for model in models:
        cache = Path(manifest['models'][model]['cache'])
        status = json.loads((cache/'status.json').read_text(encoding='utf-8'))
        if not status['complete'] or status['completed_rows']!=len(records):raise ValueError('Feature cache is incomplete; resume first')
        features[model] = np.load(cache/'features.npy',mmap_mode='r',allow_pickle=False)
        norms[model] = np.load(cache/'raw_norms.npy',mmap_mode='r',allow_pickle=False)
        print('Scoring '+names[model],flush=True)
        rank_results[model],query_rows[model],id_rows[model] = evaluate(features[model],records,args['score_block_size'],lambda s:print('  '+s,flush=True))
        stats[model] = cohesion(features[model],records,lambda s:print('  '+s,flush=True))
        health[model],spectra[model],pair_distances[model] = feature_health(features[model],norms[model],sample)
        csv_file(output/(model+'_individuals.csv'),sorted(stats[model],key=lambda r:r['within_median']))
    intervals = {}
    for protocol in PRIMARY:
        intervals[protocol] = paired_intervals([r for r in id_rows[models[0]] if r['protocol']==protocol],
                                               [r for r in id_rows[models[1]] if r['protocol']==protocol])
    first = {r['identity']:r for r in stats[models[0]]};second = {r['identity']:r for r in stats[models[1]]}
    ids = sorted(set(first)&set(second))
    comparison = []
    retrieval_by_id = {model:{(r['protocol'],r['identity']):r for r in id_rows[model]} for model in models}
    for identity in ids:
        row = {'identity':identity,'images':first[identity]['images'],
            'first_within_median':first[identity]['within_median'],'second_within_median':second[identity]['within_median'],
            'first_minus_second_within_median':first[identity]['within_median']-second[identity]['within_median'],
            'first_relative_centroid_margin':first[identity]['median_relative_centroid_margin'],
            'second_relative_centroid_margin':second[identity]['median_relative_centroid_margin']}
        for protocol in PRIMARY:
            for j,model in enumerate(models):
                metric = retrieval_by_id[model].get((protocol,identity))
                row[protocol+('_first_AP' if j==0 else '_second_AP')] = metric['AP'] if metric else None
                row[protocol+('_first_rank1' if j==0 else '_second_rank1')] = metric['rank1'] if metric else None
        comparison.append(row)
    extremes = {};groups = {}
    for model in models:
        eligible = [r for r in stats[model] if r['images']>=5 and r['camera_count']>=2]
        eligible.sort(key=lambda r:(r['within_median'],r['identity']))
        k = min(args['top_k'],len(eligible))
        extremes[model] = {'most_cohesive':eligible[:k],'most_disparate':list(reversed(eligible[-k:]))}
        for group in ('most_cohesive','most_disparate'):
            groups[model+'_'+group] = [r['identity'] for r in extremes[model][group][:args['plot_identities']]]
    nonconstant = all(float(np.ptp(pair_distances[m]))>1e-12 for m in models)
    raw_correlation = float(spearmanr(pair_distances[models[0]],pair_distances[models[1]]).statistic) if nonconstant else float('nan')
    correlation = raw_correlation if np.isfinite(raw_correlation) else None
    result = {'models':models,'retrieval':rank_results,'paired_identity_intervals':intervals,
        'cohesion_comparison':{'compared_identities':len(ids),
            'first_lower_within_median':sum(first[i]['within_median']<second[i]['within_median'] for i in ids),
            'first_higher_relative_margin':sum(first[i]['median_relative_centroid_margin']>second[i]['median_relative_centroid_margin'] for i in ids)},
        'image_relationship_spearman':correlation,'feature_health':health,
        'extreme_identity_eligibility':'at least five test images and at least two cameras',
        'extremes_ranked_by':'exact median same-person cosine distance over all query/gallery test images',
        'first_model':models[0],'second_model':models[1]}
    save_json(output/'metrics.json',result);save_json(output/'extreme_identities.json',extremes)
    csv_file(output/'ranking_summary.csv',[{'model':m,'protocol':p,**r} for m in models for p,r in rank_results[m].items()])
    csv_file(output/'per_query.csv',[{'model':m,**r} for m in models for r in query_rows[m]])
    csv_file(output/'retrieval_per_identity.csv',[{'model':m,**r} for m in models for r in id_rows[m]])
    csv_file(output/'per_identity_comparison.csv',comparison)
    csv_file(output/'feature_health.csv',[{'model':m,**health[m]} for m in models])
    paired_plot(plot_dir,models,names,rank_results,query_rows,stats,health,spectra)
    print('Building paired extreme-person plots and original-image sheets',flush=True)
    cluster_entries = make_clusters(plot_dir,records,features,models,names,groups,args)
    visualized = sorted({i for g in groups.values() for i in g})
    make_montages(output/'individuals',records,visualized,stats,models,names)
    save_json(output/'cluster_selections.json',cluster_entries)
    write_summary(output,manifest,result,extremes)
    write_html(output,manifest,result,extremes,cluster_entries)
    print('Report written: '+str(output/'index.html'),flush=True)
    return result
