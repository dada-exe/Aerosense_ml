    function export_ae_features(raw_dir, output_dir)
% EXPORT_AE_FEATURES Convertit les tables AE Features (MATLAB) en .mat v7.
%
% Les fichiers sources contiennent des objets MATLAB "table" (MCOS) que
% scipy.io ne sait pas lire directement. Le script exporte, pour chaque
% condition et chaque spécimen, un fichier numérique :
%   <output_dir>/<condition>/sample_XX.mat
% contenant :
%   features   (n_windows x n_features) double
%   time_cycle (n_windows x 1)         double
% ainsi que <output_dir>/feature_names.txt (un nom par ligne).
%
% Les fichiers de raw_dir ne sont jamais modifiés.

    raw_dir = char(raw_dir);
    output_dir = char(output_dir);
    if ~exist(raw_dir, 'dir')
        error('AeroSense:export_ae_features', ...
            'Dossier source introuvable : %s', raw_dir);
    end
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end

    files = dir(fullfile(raw_dir, 'Features_*.mat'));
    if isempty(files)
        error('AeroSense:export_ae_features', ...
            'Aucun fichier Features_*.mat dans %s', raw_dir);
    end

    reference_names = {};
    names_written = false;
    total_samples = 0;

    for k = 1:numel(files)
        filename = files(k).name;
        token = regexp(filename, ...
            '^Features_(LW\d+Int\d+)Cycle\.mat$', 'tokens', 'once');
        if isempty(token)
            error('AeroSense:export_ae_features', ...
                'Nom de fichier non reconnu : %s', filename);
        end
        condition = token{1};
        source_path = fullfile(raw_dir, filename);
        S = load(source_path);
        if ~isfield(S, 'Features')
            error('AeroSense:export_ae_features', ...
                'Variable Features absente dans %s', filename);
        end
        T = S.Features;
        if ~istable(T) || height(T) < 1 || width(T) < 1
            error('AeroSense:export_ae_features', ...
                'Table Features vide ou invalide dans %s', filename);
        end

        condition_dir = fullfile(output_dir, condition);
        if ~exist(condition_dir, 'dir')
            mkdir(condition_dir);
        end

        for r = 1:height(T)
            cell_value = T{r, 1};
            if iscell(cell_value)
                X = cell_value{1};
            else
                X = cell_value;
            end
            if ~istable(X) || height(X) < 1 || width(X) < 2
                error('AeroSense:export_ae_features', ...
                    'Table spécimen %d invalide dans %s', r, filename);
            end
            variable_names = X.Properties.VariableNames;
            if strcmp(variable_names{1}, 'Time_Cycle_') == 0
                error('AeroSense:export_ae_features', ...
                    'Première colonne inattendue dans %s spécimen %d', ...
                    filename, r);
            end
            feature_names = variable_names(2:end);
            if isempty(reference_names)
                reference_names = feature_names;
                names_path = fullfile(output_dir, 'feature_names.txt');
                fid = fopen(names_path, 'w');
                if fid < 0
                    error('AeroSense:export_ae_features', ...
                        'Impossible d''écrire %s', names_path);
                end
                for j = 1:numel(reference_names)
                    fprintf(fid, '%s\n', reference_names{j});
                end
                fclose(fid);
                names_written = true;
            elseif ~isequal(feature_names, reference_names)
                error('AeroSense:export_ae_features', ...
                    'Colonnes incohérentes dans %s spécimen %d', filename, r);
            end

            M = table2array(X);
            if ~isnumeric(M) || ndims(M) ~= 2
                error('AeroSense:export_ae_features', ...
                    'Table non numérique dans %s spécimen %d', filename, r);
            end
            time_cycle = M(:, 1);
            features = M(:, 2:end);
            target = fullfile(condition_dir, sprintf('sample_%02d.mat', r));
            save(target, 'features', 'time_cycle', '-v7');
            total_samples = total_samples + 1;
        end
        fprintf('export_ae_features: %s -> %s (%d spécimens)\n', ...
            filename, condition, height(T));
    end

    if ~names_written || isempty(reference_names)
        error('AeroSense:export_ae_features', ...
            'Aucune colonne de features exportée.');
    end
    fprintf('export_ae_features: %d fichiers spécimens, %d features\n', ...
        total_samples, numel(reference_names));
end
