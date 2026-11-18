{
  description = "Feature Sky: a planetarium for the SAE features of a small language model";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          # torch loads tiny-lm's model and SAEs; umap-learn makes the star layouts.
          # The viewer itself needs nothing: three.js comes from a CDN, and any
          # static file server will do (python -m http.server).
          pythonEnv = pkgs.python3.withPackages (ps: [ ps.numpy ps.torch ps.umap-learn ]);
        in
        {
          default = pkgs.mkShell {
            packages = [ pythonEnv ];
            # A fixed path to this Python for editors, because the store path changes on every update.
            shellHook = ''
              ln -sfn ${pythonEnv} .python-env
            '';
          };
        });
    };
}
